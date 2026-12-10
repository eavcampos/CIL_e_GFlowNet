#!/usr/bin/env python3
"""
[Diagnóstico pós-fase C, 10/12/2026] O "teto da inflação competitiva" (artigo v6.4, suplementar, seção da
fidelidade do banco) é real?

Interpretação a testar: no ImageNet-R com a ResNet-18 (cenário 2), os adapters tardios não conseguem acertar nem
as próprias imagens de treino porque os adapters ANTIGOS, congelados, já dão notas altas às imagens novas. Para
vencer, o adapter novo precisaria de uma margem que o cosseno (limitado a 1) não comporta. Com a ViT, os
adapters antigos dariam notas baixas às imagens novas, e a margem caberia.

Nada é treinado. Para cada tarefa k, nas imagens de TREINO da tarefa k (as que o adapter k viu), com o modelo
final e notas de cosseno sem padronizar, mede:
  - nota_propria  = nota vencedora do adapter k (maior nota entre as classes da tarefa k);
  - nota_antiga   = maior nota dada por QUALQUER adapter anterior (tarefas 1..k-1): é o que o treino da tarefa k
                    precisava superar (Proposição 2 (i));
  - folga         = nota_propria - nota_antiga;
  - perdidas_para_antigas = % das imagens em que um adapter anterior vence o adapter k (erro de treino causado
                    por roteamento para trás, já no treino);
  - nota_propria_max_possivel: a nota vencedora não passa de 1; folga_maxima = 1 - nota_antiga é a folga que o
                    adapter teria mesmo com nota máxima. Se nota_antiga ~ 1, nenhuma nota própria resolve: é o teto.
Por execução: Spearman entre k e nota_antiga, folga, perdidas_para_antigas.

Previsões, se a interpretação vale: no cenário 2, nota_antiga alta e crescente com k, folga perto de zero ou
negativa, perdidas_para_antigas alta e crescente; no cenário 5 (mesmo conjunto de dados, ViT), nota_antiga baixa,
folga grande, perdidas_para_antigas perto de zero. Como controle: no NCM (sem treino), nada disso depende de k.

Uso (na pasta do projeto):
    PYTHONDONTWRITEBYTECODE=1 python verificar_teto_inflacao.py CHECKPOINT [CHECKPOINT ...]
    PYTHONDONTWRITEBYTECODE=1 python verificar_teto_inflacao.py --resumo
Sugestão (oito cenários, seis sementes; só notas de cosseno, rápido):
    PYTHONDONTWRITEBYTECODE=1 python verificar_teto_inflacao.py \\
        resultados/checkpoints/checkpoint_{ncm,baseline,gauss}_cenario?_*seed{1997,1998,1999,2000,2001,2002}_*.pt \\
        | tee teto_teste.txt
Saída: <saida>/teto_<execução>.json, resumo por execução e tabela final por cenário e braço.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

PASTA = os.path.dirname(os.path.abspath(__file__))


def spearman(x, y):
    import numpy as np
    from scipy.stats import spearmanr
    if len(x) < 3 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def um_checkpoint(caminho, pasta_saida):
    import numpy as np
    import torch
    ck = torch.load(caminho, map_location="cpu", weights_only=False)
    cfg = dict(ck["configuracao"])
    nome_orig = os.path.splitext(os.path.basename(cfg.get("_arquivo_config", "config_desconhecido.json")))[0]
    nome_orig = nome_orig[len("config_"):] if nome_orig.startswith("config_") else nome_orig
    pasta_cfg = os.path.join(pasta_saida, "configs")
    os.makedirs(pasta_cfg, exist_ok=True)
    cfg_tmp = os.path.join(pasta_cfg, f"config_{nome_orig}_teto.json")
    with open(cfg_tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    sys.argv = [os.path.join(PASTA, "cil_nova_estrategia_2.py"), "--config", cfg_tmp]
    sys.path.insert(0, PASTA)
    import cil_nova_estrategia_2 as B
    import cabeca_mahalanobis as CM

    if bool(B.CFG_TREINO.get("adapter_compartilhado", False)):
        raise SystemExit("Não se aplica ao adapter_compartilhado.")
    C = B.CLASSES_POR_TAREFA
    T = len(ck["adapters_state_dicts"])
    B.NUM_TASKS, B.NUM_CLASSES_TOTAIS = T, T * C

    train_set, test_set = B.carregar_dataset_base(B.CFG_DATASET)
    tarefas = ck["tarefas_classes_originais"]
    recalc = B.montar_particao_tarefas(len(train_set.classes), T, C, B.SEED, ordem=B.ORDEM_CLASSES)
    if [list(t) for t in recalc] != [list(t) for t in tarefas]:
        raise SystemExit("A partição de classes recalculada não bate com a do checkpoint; abortado.")
    mapa, _ = B.preparar_particao_e_nomes(train_set, tarefas)
    backbone_real = B.criar_backbone_pretreinado_congelado()
    if B.CACHE_PHI:
        phi_tr, phi_te = B.preparar_cache_phi(backbone_real, train_set, test_set, B.CFG_DATASET)
        train_set = B.DatasetPhi(phi_tr.to(B.DEVICE), train_set.targets, train_set.classes)
        test_set = B.DatasetPhi(phi_te.to(B.DEVICE), test_set.targets, test_set.classes)
        backbone = B.BackboneIdentidade().to(B.DEVICE)
        del backbone_real
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        backbone = backbone_real
    loaders_treino, _, loaders_teste_acum, _, _ = B.obter_loaders_cil(
        train_set, test_set, tarefas, mapa, B.BATCH_SIZE,
        fracao_validacao=max(B.PA_FRACAO_VAL, B.FRACAO_EST_VAL), seed=B.SEED)

    adapters = []
    for sd in ck["adapters_state_dicts"]:
        ad = B.Adapter(dim=int(ck["dim_embedding"]), r=int(ck["r_adapter"]))
        ad.load_state_dict(sd)
        ad = ad.to(B.DEVICE)
        B.congelar_adapter(ad)
        adapters.append(ad)
    fc = ck["fc"].to(B.DEVICE)
    lvq = None
    if B.ALPHA_LVQ != 0:
        linhas, colunas = B.dimensionar_grade_lvq(T, C, B.UNIDADES_LVQ_POR_CLASSE)
        lvq = B.criar_mapa_lvq(linhas, colunas, B.DIM_EMBEDDING, B.NUM_CLASSES_TOTAIS, T, C)
        lvq.load_state_dict(ck["lvq_state_dict"])

    # notas de cosseno de TODOS os adapters, no teste completo e no treino de cada tarefa
    Ste, yte = B.coletar_logits(backbone, adapters, fc, lvq, loaders_teste_acum[-1])
    Ste, yte = np.asarray(Ste, float), np.asarray(yte)
    tte = yte // C
    Str = []
    for k in range(T):
        S, y = B.coletar_logits(backbone, adapters, fc, lvq, loaders_treino[k])
        Str.append((np.asarray(S, float), np.asarray(y)))

    def venc(S, k):
        return S[:, k * C:(k + 1) * C].max(1)

    por_tarefa = []
    for k in range(T):
        S_tr, y_tr = Str[k]
        propria = venc(S_tr, k)
        reg = {"tarefa": k, "n_treino": int(len(y_tr)), "nota_propria": float(propria.mean())}
        if k == 0:
            reg.update({"nota_antiga": None, "folga": None, "folga_maxima": None, "perdidas_para_antigas": None,
                        "nota_antiga_p90": None})
        else:
            antiga = np.max(np.stack([venc(S_tr, j) for j in range(k)]), axis=0)
            reg.update({"nota_antiga": float(antiga.mean()),
                        "nota_antiga_p90": float(np.percentile(antiga, 90)),
                        "folga": float((propria - antiga).mean()),
                        "folga_maxima": float((1.0 - antiga).mean()),
                        "perdidas_para_antigas": float((antiga > propria).mean() * 100)})
        reg["acc_dentro_treino"] = float((S_tr[:, k * C:(k + 1) * C].argmax(1) + k * C == y_tr).mean() * 100)
        por_tarefa.append(reg)

    ks = [p["tarefa"] for p in por_tarefa if p["tarefa"] > 0]
    corr = {ch: spearman(ks, [p[ch] for p in por_tarefa if p["tarefa"] > 0])
            for ch in ("nota_antiga", "folga", "perdidas_para_antigas", "nota_propria")}

    nome = os.path.splitext(os.path.basename(caminho))[0].replace("checkpoint_", "")
    m = re.match(r"(\w+?)_cenario(\d+)_", nome)
    saida = {"checkpoint": os.path.abspath(caminho), "execucao": nome, "braco": m.group(1) if m else None,
             "cenario": int(m.group(2)) if m else None, "seed": B.SEED, "dataset": B.CFG_DATASET["nome"],
             "backbone": B.BACKBONE, "num_tasks": T, "classes_por_tarefa": C, "por_tarefa": por_tarefa,
             "spearman_com_indice_da_tarefa": corr,
             "nota": "Exploratório, pós hoc. Imagens de treino de cada tarefa; notas de cosseno sem padronização."}
    os.makedirs(pasta_saida, exist_ok=True)
    arq = os.path.join(pasta_saida, f"teto_{nome}.json")
    with open(arq, "w", encoding="utf-8") as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)

    print(f"\n### {nome}")
    print(f"  {'tarefa':>6s} {'propria':>8s} {'antiga':>8s} {'ant_p90':>8s} {'folga':>7s} {'folga_max':>9s} "
          f"{'%perdidas':>9s} {'acc_dentro':>10s}")
    for p in por_tarefa:
        f_ = lambda v, w, d: (" " * w) if v is None else f"{v:{w}.{d}f}"
        print(f"  {p['tarefa']:6d} {p['nota_propria']:8.3f} {f_(p['nota_antiga'], 8, 3)} {f_(p['nota_antiga_p90'], 8, 3)} "
              f"{f_(p['folga'], 7, 3)} {f_(p['folga_maxima'], 9, 3)} {f_(p['perdidas_para_antigas'], 9, 1)} "
              f"{p['acc_dentro_treino']:10.1f}")
    print("  Spearman com o índice da tarefa: " + ", ".join(f"{k} {v:+.2f}" for k, v in corr.items()))
    print(f"  [JSON] {arq}")


def resumo(pasta_saida):
    import numpy as np
    linhas = {}
    for f in sorted(glob.glob(os.path.join(pasta_saida, "teto_*.json"))):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        linhas.setdefault((d["cenario"], d["braco"]), []).append(d)
    if not linhas:
        print("Nenhum JSON encontrado em", pasta_saida)
        return
    print("\n" + "=" * 112)
    print("Imagens de treino de cada tarefa (tarefas 2..T), média das execuções. Última tarefa entre parênteses.")
    print(f"{'cen':>3s} {'braço':9s} {'nota antiga':>18s} {'folga':>18s} {'% perdidas p/ antigas':>24s} "
          f"{'Spearman(k, antiga)':>20s} {'Spearman(k, %perd)':>19s}")
    for (c, b), ds in sorted(linhas.items(), key=lambda x: (x[0][0] or 0, str(x[0][1]))):
        def med(ch):
            todos = [p[ch] for d in ds for p in d["por_tarefa"] if p[ch] is not None]
            ult = [d["por_tarefa"][-1][ch] for d in ds]
            return np.mean(todos), np.mean(ult)
        a, au = med("nota_antiga"); g, gu = med("folga"); pp, pu = med("perdidas_para_antigas")
        sa = np.array([d["spearman_com_indice_da_tarefa"]["nota_antiga"] for d in ds], float)
        sp = np.array([d["spearman_com_indice_da_tarefa"]["perdidas_para_antigas"] for d in ds], float)
        cel = lambda v: f"{np.nanmean(v):+.2f} [{int((v > 0).sum())}/{int((~np.isnan(v)).sum())}]"
        print(f"{c:3d} {b:9s} {a:8.3f} ({au:6.3f}) {g:+8.3f} ({gu:+6.3f}) {pp:12.1f} ({pu:6.1f}) "
              f"{cel(sa):>20s} {cel(sp):>19s}")
    print("nota antiga = maior nota dada por um adapter anterior às imagens de treino da tarefa; folga = nota do "
          "próprio adapter menos a nota antiga; % perdidas = imagens de treino em que um adapter anterior vence.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--saida", default=os.path.join(PASTA, "resultados", "teto_inflacao"))
    ap.add_argument("--resumo", action="store_true")
    ap.add_argument("--um", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.um:
        um_checkpoint(args.checkpoints[0], args.saida)
        return
    if not args.resumo:
        falhas = []
        for ck in args.checkpoints:
            if "adapter_compartilhado" in os.path.basename(ck):
                continue
            if not os.path.exists(ck):
                print(f"[não encontrado] {ck}")
                falhas.append(ck)
                continue
            if subprocess.run([sys.executable, os.path.abspath(__file__), "--um", "--saida", args.saida, ck]).returncode != 0:
                falhas.append(ck)
        if falhas:
            print("\nFalharam:\n  " + "\n  ".join(falhas))
    resumo(args.saida)


if __name__ == "__main__":
    main()
