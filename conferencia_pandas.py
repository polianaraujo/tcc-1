"""
Conferência independente do pipeline: reimplementação em pandas, a partir dos CSVs originais do Olist,
das regras que o dbt/Snowflake aplicou. NÃO usa o Snowflake.

O que faz:
  1. Reconstrói a base de eventos, as três linhas do tempo da Feature Store e os datasets A (estado final)
     e B (estritamente anterior à compra), com as mesmas regras do projeto.
  2. Confere contagens e taxas descritas no TCC (97.817 registros, 78.253 treino, 19.564 teste etc.).
  3. Confere a diferença A x B contra assets/diff_A_vs_B.csv (gerado no Snowflake).
  4. Treina os três modelos (mesmas sementes e hiperparâmetros de script_ml.py) e compara ROC-AUC e
     PR-AUC com assets/bootstrap_pareado.csv e, para A->B, com assets/avaliacao_cruzada.csv.

Se as variáveis forem idênticas às do Snowflake, as métricas coincidem (diferenças de ~1e-6 ou menos).
É uma verificação cruzada da implementação: as duas versões partem da mesma especificação.

Uso (na pasta do projeto, com o venv ativo):
    python conferencia_pandas.py

Saída: assets/conferencia_pandas.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

AQUI = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(AQUI, "dataset_tcc")
ASSETS = os.path.join(AQUI, "assets")
FEATURES = ["SELLER_ORDER_VOLUME", "SELLER_DELAY_COUNT", "SELLER_AVG_REVIEW_SCORE"]
TARGET = "TARGET_HOUVE_ATRASO"
TOL_METRICA = 1e-3   # tolerância para métricas dos modelos (diferenças de versão de biblioteca)


# ==========================================
# 1. RECONSTRUÇÃO DO PIPELINE A PARTIR DOS CSVs
# ==========================================
def base_de_eventos():
    """Equivalente a gold_pedidos_vendedor: um registro por (pedido, vendedor)."""
    ped = pd.read_csv(
        os.path.join(CSV, "olist_orders_dataset.csv"),
        parse_dates=["order_purchase_timestamp", "order_delivered_customer_date",
                     "order_estimated_delivery_date"])
    itens = pd.read_csv(os.path.join(CSV, "olist_order_items_dataset.csv"))
    rev = pd.read_csv(os.path.join(CSV, "olist_order_reviews_dataset.csv"),
                      parse_dates=["review_answer_timestamp"])

    # Silver: pedidos sem data de compra, itens sem preço positivo e notas fora de 1 a 5 saem
    ped = ped[ped.order_purchase_timestamp.notna()]
    itens = itens[itens.price > 0]
    rev = rev[rev.review_score.between(1, 5)]

    pv = (itens[["order_id", "seller_id"]].drop_duplicates()
          .merge(ped, on="order_id")
          .rename(columns={"order_purchase_timestamp": "compra",
                           "order_delivered_customer_date": "entrega",
                           "order_estimated_delivery_date": "prometido"}))

    # Atraso = entregue em DIA posterior ao prometido (a data estimada é sempre 00:00:00)
    pv["atrasou"] = np.where(
        pv.entrega.isna(), np.nan,
        (pv.entrega.dt.normalize() > pv.prometido.dt.normalize()).astype(float))

    # Uma nota por pedido: média das notas e instante da ÚLTIMA resposta
    rpp = rev.groupby("order_id").agg(nota=("review_score", "mean"),
                                      resposta=("review_answer_timestamp", "max")).reset_index()
    pv = pv.merge(rpp, on="order_id", how="left")
    return pv[["order_id", "seller_id", "compra", "entrega", "atrasou", "nota", "resposta"]]


def linhas_do_tempo(pv):
    """Equivalentes a gold_fs_seller_volume / _delay / _review (valores acumulados por vendedor)."""
    # Volume: conhecido na COMPRA; conta todos os pedidos, inclusive os sem entrega
    vol = pv.groupby(["seller_id", "compra"]).size().rename("n").reset_index()
    vol = vol.sort_values(["seller_id", "compra"])
    vol["valor"] = vol.groupby("seller_id").n.cumsum()
    vol = vol.rename(columns={"compra": "ts"})[["seller_id", "ts", "valor"]]

    # Atrasos: conhecidos na ENTREGA
    ent = pv[pv.entrega.notna()]
    atr = ent.groupby(["seller_id", "entrega"]).atrasou.sum().rename("n").reset_index()
    atr = atr.sort_values(["seller_id", "entrega"])
    atr["valor"] = atr.groupby("seller_id").n.cumsum()
    atr = atr.rename(columns={"entrega": "ts"})[["seller_id", "ts", "valor"]]

    # Nota média: conhecida na RESPOSTA da avaliação (soma das notas / número de avaliações)
    rv = pv[pv.nota.notna() & pv.resposta.notna()]
    nt = rv.groupby(["seller_id", "resposta"]).agg(soma=("nota", "sum"), n=("nota", "size")).reset_index()
    nt = nt.sort_values(["seller_id", "resposta"])
    nt["valor"] = nt.groupby("seller_id").soma.cumsum() / nt.groupby("seller_id").n.cumsum()
    nt = nt.rename(columns={"resposta": "ts"})[["seller_id", "ts", "valor"]]
    return vol, atr, nt


def dataset_a(eventos, vol, atr, nt):
    """Cenário A: último estado de cada linha do tempo, ignorando quando o pedido aconteceu."""
    d = eventos.copy()
    for col, tl in (("SELLER_ORDER_VOLUME", vol), ("SELLER_DELAY_COUNT", atr),
                    ("SELLER_AVG_REVIEW_SCORE", nt)):
        ultimo = tl.sort_values(["seller_id", "ts"]).groupby("seller_id").valor.last()
        d[col] = d.seller_id.map(ultimo).fillna(0.0)
    return d


def dataset_b(eventos, vol, atr, nt):
    """Cenário B: estado ESTRITAMENTE anterior à compra, em cada linha do tempo (ASOF JOIN)."""
    d = eventos.sort_values("compra").copy()
    for col, tl in (("SELLER_ORDER_VOLUME", vol), ("SELLER_DELAY_COUNT", atr),
                    ("SELLER_AVG_REVIEW_SCORE", nt)):
        t = tl.sort_values("ts").rename(columns={"valor": col})
        d = pd.merge_asof(d, t, left_on="compra", right_on="ts", by="seller_id",
                          direction="backward", allow_exact_matches=False).drop(columns="ts")
        d[col] = d[col].fillna(0.0)
    return d


def preparar(df):
    """Mesma ordenação e mesmo corte 80/20 de script_ml.treinar_e_avaliar_completo."""
    df = df.rename(columns={"compra": "DATA_DO_PEDIDO", "order_id": "ORDER_ID",
                            "seller_id": "SELLER_ID", "atrasou": TARGET})
    df = df.sort_values(["DATA_DO_PEDIDO", "ORDER_ID", "SELLER_ID"]).reset_index(drop=True)
    corte = int(len(df) * 0.8)
    return df, df.iloc[:corte], df.iloc[corte:]


def criar_modelos(y_treino):
    ratio = (y_treino == 0).sum() / max((y_treino == 1).sum(), 1)
    return {
        "Random Forest": RandomForestClassifier(random_state=42, max_depth=5, n_jobs=-1, class_weight="balanced"),
        "Reg. Logística": LogisticRegression(random_state=42, max_iter=1000, class_weight="balanced"),
        "XGBoost": XGBClassifier(random_state=42, max_depth=5, scale_pos_weight=ratio, eval_metric="logloss"),
    }


# ==========================================
# 2. REGISTRO DAS CONFERÊNCIAS
# ==========================================
RESULTADOS = []


def conferir(verificacao, esperado, obtido, tol=0.0):
    ok = abs(float(esperado) - float(obtido)) <= tol
    RESULTADOS.append({"verificacao": verificacao, "esperado": esperado, "obtido": obtido,
                       "diferenca": float(obtido) - float(esperado), "ok": ok})
    print(f"  [{'OK ' if ok else 'DIF'}] {verificacao}: esperado={esperado} obtido={obtido}")


def esperado_csv(arquivo, **filtros):
    t = pd.read_csv(os.path.join(ASSETS, arquivo))
    for k, v in filtros.items():
        t = t[t[k] == v]
    assert len(t) == 1, (arquivo, filtros, len(t))
    return t.iloc[0]


if __name__ == "__main__":
    print("Reconstruindo o pipeline a partir dos CSVs...")
    pv = base_de_eventos()
    vol, atr, nt = linhas_do_tempo(pv)
    eventos = pv[pv.entrega.notna()].copy()          # população: pedidos com desfecho observável

    A, A_tr, A_te = preparar(dataset_a(eventos, vol, atr, nt))
    B, B_tr, B_te = preparar(dataset_b(eventos, vol, atr, nt))

    print("\n== Contagens e taxas (valores citados no TCC) ==")
    conferir("pares pedido-vendedor (Bronze->base de eventos)", 100010, len(pv))
    conferir("sem data de entrega (excluídos)", 2193, int(pv.entrega.isna().sum()))
    conferir("registros nos datasets (A e B)", 97817, len(A))
    conferir("registros no treino", 78253, len(A_tr))
    conferir("registros no teste", 19564, len(A_te))
    conferir("taxa de atraso total (%)", 6.69, round(100 * A[TARGET].mean(), 2))
    conferir("taxa de atraso no treino (%)", 7.51, round(100 * A_tr[TARGET].mean(), 2))
    conferir("taxa de atraso no teste (%)", 3.44, round(100 * A_te[TARGET].mean(), 2))
    # mesma população e mesmo alvo nos dois cenários
    conferir("A e B têm as mesmas chaves, na mesma ordem (1 = sim)", 1,
             int(A[["ORDER_ID", "SELLER_ID"]].equals(B[["ORDER_ID", "SELLER_ID"]])))
    conferir("A e B têm o mesmo alvo (1 = sim)", 1, int(A[TARGET].equals(B[TARGET])))

    print("\n== Diferença A x B (contra assets/diff_A_vs_B.csv, gerado no Snowflake) ==")
    for f in FEATURES:
        ref = esperado_csv("diff_A_vs_B.csv", janela="todo_periodo", variavel=f)
        # mesmo critério de analise_vazamento.comparar_datasets (np.isclose com tolerâncias padrão)
        dif = 100 * (~np.isclose(A[f].to_numpy(float), B[f].to_numpy(float))).mean()
        conferir(f"% de linhas em que A difere de B: {f}", round(ref.pct_linhas_dif, 4), round(dif, 4), 1e-3)
        conferir(f"média no Cenário A: {f}", round(ref.media_A, 4), round(A[f].mean(), 4), 1e-3)
        conferir(f"média no Cenário B: {f}", round(ref.media_B, 4), round(B[f].mean(), 4), 1e-3)

    print("\n== Modelos: ROC-AUC e PR-AUC (contra assets/bootstrap_pareado.csv e avaliacao_cruzada.csv) ==")
    y = A_te[TARGET].astype(int).to_numpy()
    assert np.array_equal(y, B_te[TARGET].astype(int).to_numpy())
    dados = {"A": (A_tr, A_te), "B": (B_tr, B_te)}
    for treino_c in ("A", "B"):
        tr = dados[treino_c][0]
        X_tr, y_tr = tr[FEATURES].astype(float), tr[TARGET].astype(int)
        for nome, modelo in criar_modelos(y_tr).items():
            modelo.fit(X_tr, y_tr)
            for teste_c in ("A", "B"):
                p = modelo.predict_proba(dados[teste_c][1][FEATURES].astype(float))[:, 1]
                auc, ap = roc_auc_score(y, p), average_precision_score(y, p)
                if treino_c == teste_c:   # experimento principal (bootstrap_pareado.csv)
                    rot = f"{nome} (Cenário {teste_c})"
                    for met, val in (("ROC-AUC", auc), ("PR-AUC", ap)):
                        ref = esperado_csv("bootstrap_pareado.csv", metrica=met, amostragem="linhas", comparacao=rot)
                        conferir(f"{met} {nome}, treino e teste em {teste_c}", round(ref.estimativa, 6), round(val, 6), TOL_METRICA)
                else:                      # avaliação cruzada (avaliacao_cruzada.csv)
                    rot = f"{nome} ({treino_c}->{teste_c})"
                    for met, val in (("ROC-AUC", auc), ("PR-AUC", ap)):
                        ref = esperado_csv("avaliacao_cruzada.csv", metrica=met, amostragem="linhas", comparacao=rot)
                        conferir(f"{met} {nome}, treino em {treino_c}, teste em {teste_c}", round(ref.estimativa, 6), round(val, 6), TOL_METRICA)

    tab = pd.DataFrame(RESULTADOS)
    os.makedirs(ASSETS, exist_ok=True)
    tab.to_csv(os.path.join(ASSETS, "conferencia_pandas.csv"), index=False)
    print(f"\n{int(tab.ok.sum())} de {len(tab)} conferências coincidem. CSV salvo em assets/conferencia_pandas.csv")
