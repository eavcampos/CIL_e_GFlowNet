#!/usr/bin/env python3
"""
[Fase B, parte 3] Análise da fase C, exatamente como descrita no PLANO_DE_ANALISE.md (Seções 3, 4.4 e 7).

Lê SÓ as execuções de teste (seeds 1997-2002; a 1993 apenas para S1b, nos cenários 4-8), identificadas pelo nome
do perfil de cada cenário (matriz_execucoes.py). Seeds de desenvolvimento nunca entram.

Calcula:
  P1  excesso de vazamento do baseline sobre o NCM (teste t pareado por cenário, Holm com 8) e mediana de D > 1;
  P2  Spearman entre o ganho da padronização e D / DE, entre cenários (permutação exata, Holm com 2, bootstrap);
  P3  (a) gauss pad. - baseline pad.; (b) gauss pad. - gauss_ca (Holm com 8 em cada);
  P4  Δ_pad do adapter compartilhado - Δ_pad do baseline (cenários 1, 2, 3, 5; Holm com 4) e |Δ_pad| < 1 pp;
  S1a gauss pad. contra ncm e fecam (Holm na família); S1b seed 1993 contra os números publicados (descritivo);
  S2  margem e margem_padronizada contra gauss (cenários 4 e 5);
  ablações A1-A3 e a cabeça Mahalanobis (exploratórias, sem correção);
  cenário 1 também com as 4 seeds nunca vistas (1999-2002); se a decisão mudar, vale a de 4 seeds (Seção 7.9).

Funciona com resultados parciais (por exemplo, depois de cada cenário): o que falta é listado, e as decisões
globais ficam marcadas como PARCIAIS até a matriz estar completa.

Uso (na pasta do projeto):
    python analisar_fase_c.py                 # tudo o que houver em resultados/results e resultados/teste/results
    python analisar_fase_c.py --ensaio        # só para testar o script com as execuções "_teste" (seed 1993)
Saída: resultados/analise/<data_hora>/ (relatorio.md, execucoes.csv, previsoes.json, tabelas/*.tex, figuras/*.pdf)
"""
import argparse
import csv
import glob
import itertools
import json
import math
import os
import re
import statistics as st
from datetime import datetime

import numpy as np
from scipy import stats

import matriz_execucoes as M

PASTA = os.path.dirname(os.path.abspath(__file__))
PASTAS = [os.path.join(PASTA, "resultados", "results"), os.path.join(PASTA, "resultados", "teste", "results")]
ALFA = 0.05
PERFIL_PARA_CENARIO = {v: k for k, v in M.CENARIOS.items()}
N_BOOTSTRAP = 10000
SEMENTE_BOOTSTRAP = 2026


# =================================================================================================== leitura
def _pct(x):
    return None if x is None else 100.0 * float(x)


def _D(v):
    if v is None:
        return None
    return float("inf") if v == "inf" else float(v)


def _media(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def extrair(d):
    """Métricas de uma execução (um JSON)."""
    m = d.get("metricas_vazamento_final") or {}
    p = d.get("metricas_vazamento_final_padronizada") or {}
    c = d.get("cabeca_mahalanobis") or {}
    cm, cp = c.get("metricas_vazamento_final") or {}, c.get("metricas_vazamento_final_padronizada") or {}
    pv = d.get("metricas_vazamento_final_padronizada_val") or {}
    mem = d.get("memoria") or {}
    n_cls = d.get("configuracao_efetiva", {}).get("num_tasks", 0) * d.get("configuracao_efetiva", {}).get("classes_por_tarefa", 0)
    if "bytes_por_classe" in mem:
        mem_cls = mem["bytes_por_classe"]
    elif "bytes_banco_por_classe_media" in mem and n_cls:
        mem_cls = mem["bytes_banco_por_classe_media"] + mem.get("bytes_prototipo_por_classe", 0) + \
            mem.get("bytes_adapters_total", 0) / n_cls
    else:
        mem_cls = None
    porT = d.get("acc_por_tarefa_apos_tarefa") or [[]]
    porT_p = d.get("acc_por_tarefa_apos_tarefa_padronizada") or [[]]
    return {
        "acc": _pct(m.get("acc")), "acc_p": _pct(p.get("acc")),
        "lam": _pct(m.get("vazamento")), "lam_p": _pct(p.get("vazamento")),
        "ewp": _pct(m.get("erro_dentro_da_tarefa")), "ewp_p": _pct(p.get("erro_dentro_da_tarefa")),
        "orac": _pct(m.get("acc_oraculo_tarefa")),
        "D": _D(m.get("indice_direcao")), "D_p": _D(p.get("indice_direcao")),
        "rec": m.get("spearman_recencia"), "sem": m.get("spearman_semantica"),
        "rec_p": p.get("spearman_recencia"), "sem_p": p.get("spearman_semantica"),
        "kappa": m.get("parcela_atribuivel_a_escala"), "DE": d.get("dispersao_escala_DE"),
        "aac": _media(d.get("acc_apos_tarefa") or []), "aac_p": _media(d.get("acc_apos_tarefa_padronizada") or []),
        "esq": d.get("esquecimento_medio"), "esq_p": d.get("esquecimento_medio_padronizado"),
        "mah": _pct(cm.get("acc")), "mah_p": _pct(cp.get("acc")),
        "mah_lam_p": _pct(cp.get("vazamento")), "mah_D_p": _D(cp.get("indice_direcao")),
        "mah_rec_p": cp.get("spearman_recencia"), "mah_sem_p": cp.get("spearman_semantica"),
        "mah_orac": _pct(cm.get("acc_oraculo_tarefa")),
        "acc_pval": _pct(pv.get("acc")),
        "mem_kb": None if mem_cls is None else mem_cls / 1024.0,
        "tempo_min": (d.get("tempos") or {}).get("total_s", 0) / 60.0,
        "acc_tarefas": porT[-1] if porT else [], "acc_tarefas_p": porT_p[-1] if porT_p else [],
    }


def carregar(ensaio):
    """{(cenário, braço, seed): métricas}, só seeds permitidas; duplicatas: vale a primeira concluída."""
    dados, origem, avisos = {}, {}, []
    arquivos = sorted(f for p in PASTAS for f in glob.glob(os.path.join(p, "results_*.json")))
    for f in arquivos:
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            avisos.append(f"ilegível: {os.path.basename(f)}")
            continue
        perfil = (d.get("configuracao_efetiva") or {}).get("perfil")
        if perfil not in PERFIL_PARA_CENARIO:
            continue
        c = PERFIL_PARA_CENARIO[perfil]
        nome = d.get("nome_config", "")
        if not nome.endswith("_" + perfil):
            continue
        braco = nome[: -len(perfil) - 1]
        eh_teste = braco.endswith("_teste")
        if eh_teste != ensaio:
            continue
        if eh_teste:
            braco = braco[: -len("_teste")]
        seed = int(d["configuracao_efetiva"]["seed"])
        permitida = (seed == M.SEED_S1B) if ensaio else (
            seed in M.SEEDS_TESTE or (seed == M.SEED_S1B and c in M.CENARIOS_S1B and braco in M.BRACOS_S1B))
        if not permitida:
            continue
        chave = (c, braco, seed)
        if chave in dados:
            avisos.append(f"duplicata ignorada (vale a primeira): {os.path.basename(f)}")
            continue
        dados[chave], origem[chave] = extrair(d), os.path.relpath(f, PASTA)
    return dados, origem, avisos


# =================================================================================================== estatística
def teste_t(dif, sinal_esperado=+1):
    """Teste t pareado (Seção 7.3). dif = lista de diferenças por seed."""
    dif = [x for x in dif if x is not None and np.isfinite(x)]
    n = len(dif)
    r = {"n": n, "media": float(np.mean(dif)) if n else None, "dp": None, "ep": None, "t": None, "p": None,
         "ic": (None, None), "sinal": f"{sum(1 for x in dif if x * sinal_esperado > 0)}/{n}"}
    if n < 2:
        return r
    dp = float(np.std(dif, ddof=1))
    ep = dp / math.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    r.update(dp=dp, ep=ep, ic=(r["media"] - tc * ep, r["media"] + tc * ep))
    if ep == 0:
        r["t"], r["p"] = (math.inf if r["media"] != 0 else 0.0), (0.0 if r["media"] != 0 else 1.0)
    else:
        r["t"] = r["media"] / ep
        r["p"] = float(2 * stats.t.sf(abs(r["t"]), n - 1))
    return r


def holm(pvals):
    """Valores p ajustados por Holm (Seção 7.5); None fica None."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    ordem = sorted(idx, key=lambda i: pvals[i])
    m, ajust, ant = len(idx), [None] * len(pvals), 0.0
    for k, i in enumerate(ordem):
        ant = max(ant, min(1.0, (m - k) * pvals[i]))
        ajust[i] = ant
    return ajust


def spearman(x, y):
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def permutacao_exata(x, y):
    """Valor p unilateral (ρ >= observado) com todas as permutações (Seção 7.6)."""
    obs = spearman(x, y)
    if not np.isfinite(obs):
        return obs, None
    ry = stats.rankdata(y)
    rx = stats.rankdata(x)
    cont = tot = 0
    for perm in itertools.permutations(range(len(y))):
        rho = np.corrcoef(rx, ry[list(perm)])[0, 1]
        cont += rho >= obs - 1e-12
        tot += 1
    return obs, cont / tot


def pareadas(dados, c, a, ca, b, cb, seeds):
    """Diferenças por seed entre (braço a, campo ca) e (braço b, campo cb), só seeds com os dois."""
    out = []
    for s in seeds:
        A, B = dados.get((c, a, s)), dados.get((c, b, s))
        if A and B and A.get(ca) is not None and B.get(cb) is not None:
            out.append(A[ca] - B[cb])
    return out


def seeds_de(c, variante4):
    return M.SEEDS_CENARIO1_NUNCA_VISTAS if (c == 1 and variante4) else M.SEEDS_TESTE


def classificar_cenario(media, p_aj, extra_ok=True, extra_refuta=False):
    if media is None:
        return "sem dados"
    if media <= 0 or extra_refuta:
        return "refutada"
    if p_aj is not None and p_aj < ALFA and extra_ok:
        return "confirmada"
    return "inconclusiva"


def global_por_cenarios(status, n_total=8):
    conf = sum(1 for s in status.values() if s == "confirmada")
    completo = len(status) == n_total and all(s != "sem dados" for s in status.values())
    if conf == n_total:
        g = "confirmada"
    elif conf >= 5:
        g = "parcialmente confirmada"
    else:
        g = "refutada" if completo else "indefinida"
    return g if completo else f"PARCIAL ({len(status)} de {n_total} cenários): {g}"


# =================================================================================================== previsões
def p1(dados, cenarios, variante4=False):
    linhas = {}
    for c in cenarios:
        sd = seeds_de(c, variante4)
        r = teste_t(pareadas(dados, c, "baseline", "lam", "ncm", "lam", sd), +1)
        Ds = [dados[(c, "baseline", s)]["D"] for s in sd if (c, "baseline", s) in dados]
        r["mediana_D"] = float(np.median(Ds)) if Ds else None
        linhas[c] = r
    aj = holm([linhas[c]["p"] for c in cenarios])
    for c, a in zip(cenarios, aj):
        r = linhas[c]
        r["p_aj"] = a
        md = r["mediana_D"]
        r["status"] = classificar_cenario(r["media"], a, extra_ok=(md is not None and md > 1),
                                          extra_refuta=(md is not None and md <= 1))
    return linhas


def p3(dados, cenarios, variante4=False):
    fam = {"a": {}, "b": {}}
    for c in cenarios:
        sd = seeds_de(c, variante4)
        fam["a"][c] = teste_t(pareadas(dados, c, "gauss", "acc_p", "baseline", "acc_p", sd), +1)
        fam["b"][c] = teste_t(pareadas(dados, c, "gauss", "acc_p", "gauss_ca", "acc", sd), +1)
    for k in fam:
        for c, a in zip(cenarios, holm([fam[k][c]["p"] for c in cenarios])):
            fam[k][c]["p_aj"] = a
    status = {}
    for c in cenarios:
        A, B = fam["a"][c], fam["b"][c]
        if A["media"] is None or B["media"] is None:
            status[c] = "sem dados"
        elif A["media"] <= 0 or B["media"] <= 0:
            status[c] = "refutada"
        elif A["p_aj"] is not None and B["p_aj"] is not None and A["p_aj"] < ALFA and B["p_aj"] < ALFA:
            status[c] = "confirmada"
        else:
            status[c] = "inconclusiva"
    return fam, status


def delta_pad(dados, c, braco, seeds):
    return {s: dados[(c, braco, s)]["acc_p"] - dados[(c, braco, s)]["acc"] for s in seeds
            if (c, braco, s) in dados and dados[(c, braco, s)]["acc_p"] is not None}


def p4(dados, variante4=False):
    cen = [c for c in M.CENARIOS_COMPARTILHADO]
    linhas = {}
    for c in cen:
        sd = seeds_de(c, variante4)
        dc, db = delta_pad(dados, c, M.BRACO_COMPARTILHADO, sd), delta_pad(dados, c, "baseline", sd)
        comuns = sorted(set(dc) & set(db))
        r = teste_t([dc[s] - db[s] for s in comuns], -1)
        r["delta_pad_compartilhado"] = float(np.mean([dc[s] for s in comuns])) if comuns else None
        linhas[c] = r
    for c, a in zip(cen, holm([linhas[c]["p"] for c in cen])):
        linhas[c]["p_aj"] = a
    completo = all(linhas[c]["n"] >= 2 for c in cen)
    if any(linhas[c]["media"] is not None and linhas[c]["media"] >= 0 for c in cen):
        g = "refutada"
    elif completo and all(linhas[c]["media"] < 0 and linhas[c]["p_aj"] is not None and linhas[c]["p_aj"] < ALFA
                          and abs(linhas[c]["delta_pad_compartilhado"]) < 1 for c in cen):
        g = "confirmada"
    else:
        g = "inconclusiva"
    return linhas, (g if completo else f"PARCIAL: {g}")


def pontos_p2(dados, cenarios, variante4=False, reamostrar=None):
    """Por cenário: Δ_pad médio, mediana de D (baseline bruto) e DE médio. reamostrar: {c: lista de seeds}."""
    pts = {}
    for c in cenarios:
        sd = reamostrar[c] if reamostrar else seeds_de(c, variante4)
        dp = delta_pad(dados, c, "baseline", sorted(set(sd)))
        if not dp:
            continue
        vals_dp = [dp[s] for s in sd if s in dp]
        Ds = [dados[(c, "baseline", s)]["D"] for s in sd if (c, "baseline", s) in dados]
        DEs = [dados[(c, "baseline", s)]["DE"] for s in sd if (c, "baseline", s) in dados
               and dados[(c, "baseline", s)]["DE"] is not None]
        if vals_dp and Ds and DEs:
            pts[c] = (float(np.mean(vals_dp)), float(np.median(Ds)), float(np.mean(DEs)))
    return pts


def p2(dados, cenarios, variante4=False):
    pts = pontos_p2(dados, cenarios, variante4)
    cs = sorted(pts)
    res = {"pontos": pts, "n_cenarios": len(cs)}
    if len(cs) < 3:
        res["status"] = f"PARCIAL ({len(cs)} cenários): sem cenários suficientes"
        return res
    dp = [pts[c][0] for c in cs]
    for nome, j in (("D", 1), ("DE", 2)):
        rho, p = permutacao_exata([pts[c][j] for c in cs], dp)
        res[nome] = {"rho": rho, "p": p}
    for nome, a in zip(("D", "DE"), holm([res["D"]["p"], res["DE"]["p"]])):
        res[nome]["p_aj"] = a
    # bootstrap (Seção 7.6): reamostra as seeds de cada cenário
    rng = np.random.default_rng(SEMENTE_BOOTSTRAP)
    boots = {"D": [], "DE": []}
    for _ in range(N_BOOTSTRAP):
        ream = {c: list(rng.choice(seeds_de(c, variante4), size=len(seeds_de(c, variante4)), replace=True))
                for c in cs}
        q = pontos_p2(dados, cs, variante4, reamostrar=ream)
        if len(q) != len(cs):
            continue
        y = [q[c][0] for c in cs]
        for nome, j in (("D", 1), ("DE", 2)):
            r = spearman([q[c][j] for c in cs], y)
            if np.isfinite(r):
                boots[nome].append(r)
    for nome in ("D", "DE"):
        b = boots[nome]
        res[nome]["ic_bootstrap"] = (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if b else (None, None)
    conf = any(res[k]["rho"] > 0 and res[k]["p_aj"] is not None and res[k]["p_aj"] < ALFA for k in ("D", "DE"))
    refut = all(not (res[k]["rho"] > 0) for k in ("D", "DE"))
    g = "confirmada" if conf else ("refutada" if refut else "inconclusiva")
    res["status"] = g if len(cs) == 8 else f"PARCIAL ({len(cs)} de 8 cenários): {g}"
    return res


def s1a(dados, cenarios, variante4=False):
    linhas, ps = [], []
    for c in cenarios:
        sd = seeds_de(c, variante4)
        for ref in ("ncm", "fecam"):
            r = teste_t(pareadas(dados, c, "gauss", "acc_p", ref, "acc", sd), +1)
            r.update(cenario=c, ref=ref)
            linhas.append(r)
            ps.append(r["p"])
    for r, a in zip(linhas, holm(ps)):
        r["p_aj"] = a
    return linhas


def comparacoes_simples(dados, cenarios, pares, corrigir):
    """pares: lista de (rótulo, braço A, campo A, braço B, campo B). Holm na família se corrigir."""
    linhas = []
    for c in cenarios:
        for rot, a, ca, b, cb in pares:
            r = teste_t(pareadas(dados, c, a, ca, b, cb, M.SEEDS_TESTE), +1)
            r.update(cenario=c, rotulo=rot)
            linhas.append(r)
    if corrigir:
        for r, a in zip(linhas, holm([r["p"] for r in linhas])):
            r["p_aj"] = a
    return linhas


# =================================================================================================== figuras
def figura_assinatura(dados, c, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sd = M.SEEDS_TESTE
    grupos = [
        ("Shared space (no adapters)", "#257de0", "o",
         [("ncm", "sem", "rec", "D", "NCM"), ("ncm", "mah_sem_p", "mah_rec_p", "mah_D_p", "NCM, Mah."),
          ("fecam", "sem", "rec", "D", "FeCAM")]),
        ("Adapters, raw scores", "#f47230", "s", [("baseline", "sem", "rec", "D", "Baseline"), ("gauss", "sem", "rec", "D", "Gauss")]),
        ("Adapters, cosine std", "#00b894", "^", [("baseline", "sem_p", "rec_p", "D_p", "Baseline"), ("gauss", "sem_p", "rec_p", "D_p", "Gauss")]),
        ("Adapters, Mahalanobis std", "#f2a600", "D", [("baseline", "mah_sem_p", "mah_rec_p", "mah_D_p", "Baseline"),
                                                      ("gauss", "mah_sem_p", "mah_rec_p", "mah_D_p", "Gauss")]),
    ]
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"width_ratios": [1.45, 1]})
    a1.axhline(0, color="#e3e3e3", lw=0.8, zorder=0); a1.axvline(0, color="#e3e3e3", lw=0.8, zorder=0)
    algum = False
    for j, (rot, cor, mk, pts) in enumerate(grupos):
        for i, (b, kx, ky, kd, nome) in enumerate(pts):
            L = [dados[(c, b, s)] for s in sd if (c, b, s) in dados and dados[(c, b, s)].get(kx) is not None]
            if not L:
                continue
            algum = True
            xs, ys = [x[kx] for x in L], [x[ky] for x in L]
            mx, my = float(np.mean(xs)), float(np.mean(ys))
            if len(L) > 1:
                a1.errorbar(mx, my, xerr=np.std(xs, ddof=1), yerr=np.std(ys, ddof=1), fmt="none", ecolor=cor,
                            elinewidth=0.7, alpha=0.45, zorder=1)
            a1.plot(mx, my, mk, ms=6.5, color=cor, mec="white", mew=1.0, zorder=3, label=rot if i == 0 else None)
            Ds = [x[kd] for x in L if x.get(kd) is not None and np.isfinite(x[kd])]
            if Ds:
                xpos = j + (i - (len(pts) - 1) / 2) * 0.22
                a2.plot([xpos] * len(Ds), Ds, mk, ms=3, color=cor, alpha=0.35, mew=0)
                a2.plot(xpos, float(np.mean(Ds)), mk, ms=6.5, color=cor, mec="white", mew=1.0)
    if not algum:
        plt.close(fig)
        return False
    a1.set_xlabel(r"$\rho_{\mathrm{sem}}$: leakage follows class similarity $\rightarrow$")
    a1.set_ylabel(r"$\rho_{\mathrm{rec}}$: leakage goes to newer tasks $\rightarrow$")
    a1.set_title(f"(a) Origin of leakage — scenario {c}", loc="left", fontsize=8.5)
    a2.axhline(1, color="#6b6b6b", lw=0.7, ls=(0, (3, 2)))
    a2.set_yscale("log")
    a2.set_xticks(range(4)); a2.set_xticklabels(["Shared", "Raw", "Cosine\nstd", "Mah.\nstd"])
    a2.set_ylabel(r"$D$ = leakage to newer / to older tasks")
    a2.set_title("(b) Direction of leakage", loc="left", fontsize=8.5)
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(caminho, bbox_inches="tight")
    plt.close(fig)
    return True


def figura_p2(res, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = res["pontos"]
    if len(pts) < 2:
        return False
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for ax, j, rot, logx in ((axs[0], 1, r"median $D$ of the baseline (raw scores, log)", True),
                             (axs[1], 2, r"mean scale dispersion DE of the baseline", False)):
        for c, v in sorted(pts.items()):
            x = v[j] if np.isfinite(v[j]) else np.nan
            ax.plot(x, v[0], "o", ms=6, color="#257de0", mec="white", mew=1.0)
            ax.annotate(str(c), (x, v[0]), xytext=(4, 3), textcoords="offset points", fontsize=7)
        if logx:
            from matplotlib.ticker import ScalarFormatter, NullFormatter
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(rot)
        ax.set_ylabel(r"standardization gain $\Delta_{\mathrm{pad}}$ (pp)")
        k = "D" if j == 1 else "DE"
        if k in res:
            pv = res[k]["p"]
            ptxt = "< 0.001" if pv is not None and pv < 0.001 else (f"= {pv:.3f}" if pv is not None else "= n/a")
            ax.set_title(fr"Spearman $\rho$ = {res[k]['rho']:.2f}, one-sided $p$ {ptxt}", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(caminho, bbox_inches="tight")
    plt.close(fig)
    return True


# =================================================================================================== relatório
def f(x, d=2, sinal=False):
    if x is None:
        return "—"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return (f"{x:+.{d}f}" if sinal else f"{x:.{d}f}")


def fp(p):
    if p is None:
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def linha_teste(r):
    lo, hi = r["ic"]
    return (f"{f(r['media'], 2, True)} [{f(lo, 2, True)}; {f(hi, 2, True)}] · {r['sinal']} · p = {fp(r['p'])}"
            + (f" · p aj. = {fp(r.get('p_aj'))}" if r.get("p_aj") is not None else ""))


def desc(dados, c, b, campo, seeds):
    v = [dados[(c, b, s)][campo] for s in seeds if (c, b, s) in dados and dados[(c, b, s)].get(campo) is not None]
    v = [x for x in v if np.isfinite(x)]
    if not v:
        return "—"
    return f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ensaio", action="store_true", help="usa as execuções '_teste' (seed 1993) só para testar o script")
    ap.add_argument("--saida", default=None)
    args = ap.parse_args()
    if args.ensaio:   # no ensaio, a seed 1993 faz o papel de todas
        M.SEEDS_TESTE = [M.SEED_S1B]
        M.SEEDS_CENARIO1_NUNCA_VISTAS = [M.SEED_S1B]

    dados, origem, avisos = carregar(args.ensaio)
    saida = args.saida or os.path.join(PASTA, "resultados", "analise", datetime.now().strftime("%Y%m%d_%H%M%S") +
                                       ("_ENSAIO" if args.ensaio else ""))
    os.makedirs(os.path.join(saida, "tabelas"), exist_ok=True)
    os.makedirs(os.path.join(saida, "figuras"), exist_ok=True)

    esperadas = [(c, b, s) for (c, b, s) in M.execucoes_esperadas() if s in M.SEEDS_TESTE or s == M.SEED_S1B]
    if args.ensaio:
        esperadas = sorted({(c, b, M.SEED_S1B) for (c, b, _) in M.execucoes_esperadas(incluir_s1b=False)})
    faltam = [e for e in esperadas if e not in dados]
    cen_com_dados = sorted({c for (c, b, s) in dados if s in M.SEEDS_TESTE})

    # ---------------------------------------------------------------- previsões (6 seeds e variante 4 seeds)
    R = {}
    for var in (False, True):
        tag = "4seeds" if var else "6seeds"
        R[tag] = {"P1": p1(dados, cen_com_dados, var), "P3": p3(dados, cen_com_dados, var),
                  "P4": p4(dados, var), "S1a": s1a(dados, cen_com_dados, var)}
    R["P2"] = p2(dados, cen_com_dados, False)
    R["P2_4seeds"] = p2(dados, cen_com_dados, True) if 1 in cen_com_dados else None

    def final_status(pred):
        a = {c: R["6seeds"][pred][c]["status"] for c in cen_com_dados} if pred == "P1" else dict(R["6seeds"]["P3"][1])
        b = {c: R["4seeds"][pred][c]["status"] for c in cen_com_dados} if pred == "P1" else dict(R["4seeds"]["P3"][1])
        if 1 in a and a[1] != b.get(1):
            a[1] = b[1] + " (vale a de 4 seeds)"
        return a

    fin = {"P1": final_status("P1"), "P3": final_status("P3")}
    glob_ = {k: global_por_cenarios({c: s.split(" (")[0] for c, s in v.items()}) for k, v in fin.items()}

    S2 = comparacoes_simples(dados, [c for c in M.CENARIOS_ABLACOES if c in cen_com_dados],
                             [("margem − gauss", "margem", "acc_p", "gauss", "acc_p"),
                              ("margem_padronizada − gauss", "margem_padronizada", "acc_p", "gauss", "acc_p")], True)
    ABL = comparacoes_simples(dados, [c for c in M.CENARIOS_ABLACOES if c in cen_com_dados],
                              [("A1: estatísticas da validação − do treino (mesmo modelo)", "baseline_estatval", "acc_pval",
                                "baseline_estatval", "acc_p"),
                               ("A2: λ_pn 0,25 − 0,5", "gauss_lambda025", "acc_p", "gauss", "acc_p"),
                               ("A2: λ_pn 1,0 − 0,5", "gauss_lambda1", "acc_p", "gauss", "acc_p"),
                               ("A3: posto 8 − 32", "gauss_posto8", "acc_p", "gauss", "acc_p")], False)
    MAH = comparacoes_simples(dados, cen_com_dados,
                              [("baseline + Mahalanobis pad. − fecam", "baseline", "mah_p", "fecam", "acc"),
                               ("gauss + Mahalanobis pad. − fecam", "gauss", "mah_p", "fecam", "acc"),
                               ("ncm + Mahalanobis − fecam", "ncm", "mah", "fecam", "acc")], False)

    # ---------------------------------------------------------------- CSV por execução
    campos = ["acc", "acc_p", "aac", "aac_p", "lam", "lam_p", "ewp", "ewp_p", "orac", "D", "D_p", "rec", "sem",
              "rec_p", "sem_p", "kappa", "DE", "esq", "esq_p", "mah", "mah_p", "mah_lam_p", "mah_D_p", "mah_rec_p",
              "mah_sem_p", "mah_orac", "acc_pval", "mem_kb", "tempo_min"]
    with open(os.path.join(saida, "execucoes.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["cenario", "braco", "seed"] + campos + ["arquivo"])
        for k in sorted(dados):
            w.writerow(list(k) + [dados[k][c] for c in campos] + [origem[k]])

    # ---------------------------------------------------------------- relatório
    L = []
    add = L.append
    add(f"# Análise da fase C{' — ENSAIO (execuções _teste, seed 1993; NÃO são resultados)' if args.ensaio else ''}")
    add(f"\nGerado em {datetime.now():%d/%m/%Y %H:%M}. Execuções lidas: {len(dados)}. "
        f"Cenários com dados de teste: {cen_com_dados or 'nenhum'}.")
    add(f"\n**Execuções que o plano exige e ainda faltam: {len(faltam)} de {len(esperadas)}.**")
    if faltam:
        por_c = {}
        for c, b, s in faltam:
            por_c.setdefault(c, []).append(f"{b}/{s}")
        for c in sorted(por_c):
            add(f"- cenário {c}: {len(por_c[c])} faltando" + (f" ({', '.join(por_c[c][:12])}{' ...' if len(por_c[c]) > 12 else ''})"))
    for a in avisos:
        add(f"- aviso: {a}")

    add("\n## Resumo das decisões (Seção 7.10)\n")
    add("| Previsão | Resultado |\n|---|---|")
    add(f"| P1 | {glob_['P1']} |")
    add(f"| P2 | {R['P2']['status']} |")
    add(f"| P3 | {glob_['P3']} |")
    add(f"| P4 | {R['6seeds']['P4'][1]} (variante com 4 seeds no cenário 1: {R['4seeds']['P4'][1]}) |")

    add("\n## P1 — excesso de vazamento do baseline (bruto) sobre o NCM\n")
    add("Diferença Λ(baseline) − Λ(ncm), em pp: média [IC 95%] · seeds com o sinal esperado · p · p ajustado (Holm, 8). "
        "D: mediana do índice de direção do baseline.\n")
    add("| Cenário | Diferença | D (mediana) | Situação |\n|---|---|---|---|")
    for c in cen_com_dados:
        r = R["6seeds"]["P1"][c]
        add(f"| {c}. {M.DESCRICAO[c]} | {linha_teste(r)} | {f(r['mediana_D'])} | {fin['P1'][c]} |")
    if 1 in cen_com_dados:
        r = R["4seeds"]["P1"][1]
        add(f"| 1 (só 1999–2002) | {linha_teste(r)} | {f(r['mediana_D'])} | {r['status']} |")

    add("\n## P2 — os indicadores de escala preveem o ganho da padronização\n")
    pts = R["P2"]["pontos"]
    add("| Cenário | Δ_pad médio (pp) | D mediano | DE médio |\n|---|---|---|---|")
    for c in sorted(pts):
        add(f"| {c} | {f(pts[c][0])} | {f(pts[c][1])} | {f(pts[c][2])} |")
    for k in ("D", "DE"):
        if k in R["P2"]:
            q = R["P2"][k]
            add(f"\n- Spearman(Δ_pad, {k}) = {f(q['rho'])}; p unilateral (permutação exata) = {fp(q['p'])}; "
                f"p ajustado (Holm, 2) = {fp(q.get('p_aj'))}; IC 95% bootstrap = [{f(q['ic_bootstrap'][0])}; {f(q['ic_bootstrap'][1])}]")
    add(f"\nSituação: **{R['P2']['status']}**.")
    if R.get("P2_4seeds") and "D" in R["P2_4seeds"]:
        q = R["P2_4seeds"]
        add(f"\nVariante com o cenário 1 só nas seeds 1999–2002: ρ(D) = {f(q['D']['rho'])} (p = {fp(q['D']['p'])}); "
            f"ρ(DE) = {f(q['DE']['rho'])} (p = {fp(q['DE']['p'])}); situação: {q['status']}.")

    add("\n## P3 — a recusa acrescenta ganho depois da padronização e supera o realinhamento\n")
    add("(a) gauss pad. − baseline pad.; (b) gauss pad. − gauss_ca; acurácia final em pp; Holm com 8 em cada família.\n")
    add("| Cenário | (a) | (b) | Situação |\n|---|---|---|---|")
    fam = R["6seeds"]["P3"][0]
    for c in cen_com_dados:
        add(f"| {c} | {linha_teste(fam['a'][c])} | {linha_teste(fam['b'][c])} | {fin['P3'][c]} |")
    if 1 in cen_com_dados:
        fam4 = R["4seeds"]["P3"][0]
        add(f"| 1 (só 1999–2002) | {linha_teste(fam4['a'][1])} | {linha_teste(fam4['b'][1])} | {R['4seeds']['P3'][1][1]} |")

    add("\n## P4 — com um adapter compartilhado, a escala importa pouco\n")
    add("(a) Δ_pad(compartilhado) − Δ_pad(baseline), em pp, esperado negativo; (b) Δ_pad médio do compartilhado.\n")
    add("| Cenário | (a) | (b) |\n|---|---|---|")
    for c, r in R["6seeds"]["P4"][0].items():
        add(f"| {c} | {linha_teste(r)} | {f(r['delta_pad_compartilhado'])} |")
    add(f"\nSituação: **{R['6seeds']['P4'][1]}**.")

    add("\n## S1a — gauss padronizado contra os classificadores sem treino\n")
    add("| Cenário | Referência | Diferença de acurácia final (pp) |\n|---|---|---|")
    for r in R["6seeds"]["S1a"]:
        add(f"| {r['cenario']} | {r['ref']} | {linha_teste(r)} |")

    add("\n## S1b — seed 1993 contra os números publicados (descritivo)\n")
    cab = ["ncm", "fecam", "gauss_ca", "baseline (bruto)", "baseline (pad.)", "gauss (bruto)", "gauss (pad.)",
           "gauss + Mah. pad."] + list(M.PUBLICADOS)
    add("| Cenário | " + " | ".join(cab) + " |\n|" + "---|" * (len(cab) + 1))
    for c in M.CENARIOS_S1B:
        def v(b, k):
            x = dados.get((c, b, M.SEED_S1B), {}).get(k)
            return f(x, 2) if x is not None else "—"
        celulas = [v("ncm", "acc"), v("fecam", "acc"), v("gauss_ca", "acc"), v("baseline", "acc"), v("baseline", "acc_p"),
                   v("gauss", "acc"), v("gauss", "acc_p"), v("gauss", "mah_p")] + \
                  [f(M.PUBLICADOS[m].get(c), 2) for m in M.PUBLICADOS]
        add(f"| {c} | " + " | ".join(celulas) + " |")

    add("\n## S2 — seleção pela margem contra sorteio (cenários 4 e 5; Holm na família)\n")
    add("| Cenário | Comparação | Diferença (pp) |\n|---|---|---|")
    for r in S2:
        add(f"| {r['cenario']} | {r['rotulo']} | {linha_teste(r)} |")

    add("\n## Ablações A1–A3 (exploratórias, p sem correção)\n")
    add("| Cenário | Comparação | Diferença (pp) |\n|---|---|---|")
    for r in ABL:
        add(f"| {r['cenario']} | {r['rotulo']} | {linha_teste(r)} |")

    add("\n## Exploratória — cabeça Mahalanobis contra o FeCAM\n")
    add("| Cenário | Comparação | Diferença (pp) |\n|---|---|---|")
    for r in MAH:
        add(f"| {r['cenario']} | {r['rotulo']} | {linha_teste(r)} |")

    add("\n## Tabela descritiva por cenário (média ± desvio-padrão nas seeds de teste)\n")
    cols = [("acc", "Acurácia"), ("acc_p", "Acurácia pad."), ("aac", "AAC"), ("aac_p", "AAC pad."), ("lam", "Λ"),
            ("lam_p", "Λ pad."), ("ewp", "E_WP"), ("orac", "Oráculo"), ("D", "D"), ("DE", "DE"), ("esq", "Esquec."),
            ("mah", "Mah."), ("mah_p", "Mah. pad."), ("mem_kb", "KB/classe"), ("tempo_min", "min")]
    for c in cen_com_dados:
        add(f"\n### Cenário {c}: {M.DESCRICAO[c]}\n")
        add("| Braço | " + " | ".join(r for _, r in cols) + " |\n|" + "---|" * (len(cols) + 1))
        for b in M.bracos_do_cenario(c):
            add(f"| {b} | " + " | ".join(desc(dados, c, b, k, M.SEEDS_TESTE) for k, _ in cols) + " |")
        if c == 8:
            add("\nVTAB: acurácia por tarefa no fim (o teste é dominado pela tarefa do EuroSAT; Seção 4.1).\n")
            for b in ("ncm", "fecam", "baseline", "gauss"):
                Ls = [dados[(c, b, s)] for s in M.SEEDS_TESTE if (c, b, s) in dados]
                if Ls:
                    m_ = np.mean([x["acc_tarefas"] for x in Ls], axis=0)
                    add(f"- {b}: " + ", ".join(f"{x:.1f}" for x in m_))

    # ---------------------------------------------------------------- figuras e saídas
    figs = []
    for c in cen_com_dados:
        if figura_assinatura(dados, c, os.path.join(saida, "figuras", f"assinatura_cenario{c}.pdf")):
            figs.append(f"figuras/assinatura_cenario{c}.pdf")
    if figura_p2(R["P2"], os.path.join(saida, "figuras", "p2.pdf")):
        figs.append("figuras/p2.pdf")
    add("\n## Figuras\n")
    for x in figs:
        add(f"- {x}")

    # tabela LaTeX das previsões por cenário (P1 e P3)
    with open(os.path.join(saida, "tabelas", "previsoes.tex"), "w", encoding="utf-8") as fh:
        fh.write("% Gerado por analisar_fase_c.py\n\\begin{tabular}{@{}lccc@{}}\n\\toprule\n"
                 "Scenario & P1: $\\Lambda_{\\mathrm{base}}-\\Lambda_{\\mathrm{NCM}}$ & P3(a): gauss$-$baseline & P3(b): gauss$-$gauss\\_ca \\\\\n\\midrule\n")
        for c in cen_com_dados:
            def cel(r):
                lo, hi = r["ic"]
                return "--" if r["media"] is None else f"${r['media']:+.1f}$ [{f(lo, 1, True)}, {f(hi, 1, True)}], {r['sinal']}"
            fh.write(f"{c} & {cel(R['6seeds']['P1'][c])} & {cel(fam['a'][c])} & {cel(fam['b'][c])} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

    with open(os.path.join(saida, "relatorio.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    def limpar(o):
        if isinstance(o, dict):
            return {str(k): limpar(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [limpar(v) for v in o]
        if isinstance(o, float) and not math.isfinite(o):
            return str(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return o
    with open(os.path.join(saida, "previsoes.json"), "w", encoding="utf-8") as fh:
        json.dump(limpar({"R": R, "final": fin, "global": glob_, "S2": S2, "ablacoes": ABL, "mahalanobis": MAH,
                          "faltam": faltam}), fh, indent=2, ensure_ascii=False)
    print(f"Relatório: {os.path.join(saida, 'relatorio.md')}")
    print(f"Execuções lidas: {len(dados)}; faltam {len(faltam)} de {len(esperadas)}.")
    for k, v in (("P1", glob_["P1"]), ("P2", R["P2"]["status"]), ("P3", glob_["P3"]), ("P4", R["6seeds"]["P4"][1])):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
