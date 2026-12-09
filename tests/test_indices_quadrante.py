"""
Testes do quadrante da aba Índices (indices.compute_quadrant_data) depois
da revisão de 09/12/2026: margem de erro da tendência e marcação dos
índices que são parte do índice de referência.

Bancos de brinquedo com a resposta conhecida de antemão.
"""

import numpy as np
import pandas as pd

from indices import _media_e_erro, compute_quadrant_data
from metadata import classify_columns


def _meta(d: pd.DataFrame) -> dict:
    return classify_columns(d, list(d.columns), list(d.columns))


def test_erro_padrao_com_peso_igual_e_o_de_livro():
    # Peso igual: n efetivo = n, e o erro-padrão é desvio (populacional) / raiz(n).
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0] * 20)
    w = pd.Series(np.ones(len(x)))
    media, ep = _media_e_erro(x, w)
    assert media == 3.0
    assert np.isclose(ep, x.std(ddof=0) / np.sqrt(len(x)))


def test_peso_desigual_aumenta_o_erro():
    # Mesmo dado, peso desigual: n efetivo menor, erro maior.
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0] * 20)
    _, ep_igual = _media_e_erro(x, pd.Series(np.ones(len(x))))
    _, ep_desigual = _media_e_erro(x, pd.Series(np.tile([1.0, 1.0, 1.0, 1.0, 9.0], 20)))
    assert ep_desigual > ep_igual


def _banco_dois_anos(salto: float, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    base = rng.normal(3.0, 0.8, 2 * n).clip(1, 5)
    base[n:] += salto
    return pd.DataFrame({
        "ANO": ["2025"] * n + ["2026"] * n,
        "IFA_media": base,
        "IAG_media": base + rng.normal(0, 0.3, 2 * n),
        "PESO": np.ones(2 * n),
    })


def test_tendencia_grande_e_clara_e_pequena_nao():
    for salto, esperado in [(0.5, True), (0.0, False)]:
        d = _banco_dois_anos(salto)
        q = compute_quadrant_data(d, _meta(d), {"IFA": "IFA_media"}, d["PESO"], "ANO", "IFA")
        assert np.isclose(q.loc["IFA", "tendencia"], d.loc[d.ANO == "2026", "IFA_media"].mean() - d.loc[d.ANO == "2025", "IFA_media"].mean())
        assert bool(q.loc["IFA", "tendencia_clara"]) is esperado


def test_partes_do_im_sao_marcadas_so_quando_o_im_e_a_referencia():
    rng = np.random.default_rng(5)
    n = 300
    partes = {k: rng.normal(3, 0.7, n) for k in ["IMC_media", "IMRU_media", "IMRS_media"]}
    d = pd.DataFrame({
        "ANO": ["2026"] * n,
        **partes,
        "IM_media": np.mean(list(partes.values()), axis=0),
        "IAG_media": rng.normal(3, 0.7, n),
        "PESO": np.ones(n),
    })
    mapa = {k.replace("_media", ""): k for k in d.columns if k.endswith("_media")}
    com_im = compute_quadrant_data(d, _meta(d), mapa, d["PESO"], "ANO", "IM")
    assert set(com_im.index[com_im["parte_da_referencia"]]) == {"IMC", "IMRU", "IMRS"}
    com_iag = compute_quadrant_data(d, _meta(d), mapa, d["PESO"], "ANO", "IAG")
    assert not com_iag["parte_da_referencia"].any()


# ── boxplot por cidade (indices.compute_index_box) ──

def test_boxplot_quartis_e_base_pequena():
    from indices import compute_index_box

    # 5 cidades com 40 entrevistas e médias 1..5, e uma com 3 entrevistas (nota 5).
    linhas = []
    for k, nota in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
        linhas += [{"CIDADES": f"C{k}", "IFA_media": nota, "PESO": 1.0}] * 40
    linhas += [{"CIDADES": "Pequena", "IFA_media": 5.0, "PESO": 1.0}] * 3
    d = pd.DataFrame(linhas)
    pontos, resumo = compute_index_box(d, _meta(d), {"IFA": "IFA_media"}, d["PESO"], "CIDADES", base_pequena=30)
    r = resumo.loc["IFA"]
    assert r["unidades"] == 5 and r["fora_da_caixa"] == 1          # a cidade de 3 entrevistas fica fora
    assert (r["q1"], r["mediana"], r["q3"]) == (2.0, 3.0, 4.0)       # quartis das 5 cidades, cada uma contando igual
    assert r["minimo_unidade"] == "C0" and r["maximo_unidade"] == "C4"
    assert not pontos.loc[pontos["unidade"] == "Pequena", "na_caixa"].iloc[0]


def test_boxplot_bigode_de_tukey_deixa_a_cidade_extrema_de_fora():
    from indices import compute_index_box

    medias = [3.0, 3.1, 3.2, 3.3, 3.4, 1.0]   # a última está muito abaixo das outras
    d = pd.DataFrame([{"CIDADES": f"C{k}", "IFA_media": m, "PESO": 1.0} for k, m in enumerate(medias) for _ in range(30)])
    _, resumo = compute_index_box(d, _meta(d), {"IFA": "IFA_media"}, d["PESO"], "CIDADES", base_pequena=30)
    r = resumo.loc["IFA"]
    assert r["minimo"] == 1.0          # continua sendo o mínimo
    assert r["bigode_baixo"] == 3.0    # mas o bigode para na cidade mais baixa "dentro do padrão"
