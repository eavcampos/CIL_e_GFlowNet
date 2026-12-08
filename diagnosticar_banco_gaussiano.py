#!/usr/bin/env python3
"""
[Diagnóstico pós-fase C, 07/12/2026] As gaussianas guardadas representam bem as imagens antigas?

Pergunta: por que a recusa (pseudo-negativos) não reduziu o vazamento para a frente no cenário 2 (ImageNet-R
com a ResNet-18), quando reduziu nos outros sete? A Proposição 5 do artigo diz que o termo dos pseudo-negativos
é igual ao termo cruzado que falta no objetivo SE a gaussiana guardada q_c tiver a mesma distribuição que as
features reais phi da classe c. Hipótese: no cenário 2 o banco é pouco fiel, de um jeito que importa para os
adapters. O adapter aprende a recusar as features sintéticas, mas isso não se transfere para as imagens reais.

Nada é treinado. Para cada checkpoint, o banco de gaussianas salvo é recarregado, e para cada classe são
sorteadas tantas features sintéticas quantas são as imagens de teste da classe, exatamente como no treino
(inclusive a ReLU aplicada às amostras quando o cenário usa a ResNet).

Medidas
  A. Fidelidade das features (sem adapters):
     - cosseno entre a média das sintéticas e a média das reais de cada classe;
     - razão entre as normas médias (sintética / real);
     - fração de coordenadas iguais a zero (a ResNet produz features esparsas e não negativas; a gaussiana
       com ReLU pode não reproduzir isso);
     - acurácia de um classificador linear treinado para separar sintéticas de reais (teste de duas amostras
       por classificador): 50% = indistinguíveis; 100% = completamente distintas.
  B. Fidelidade de função (com o modelo final, notas de cosseno sem padronizar), para as classes de cada tarefa:
     - vazamento para a frente das imagens REAIS de teste, das imagens REAIS de treino e das features
       SINTÉTICAS: fração atribuída a uma tarefa mais nova;
     - acurácia nas três.
     O teste decisivo compara linha de base e Gauss no mesmo cenário:
       redução nas sintéticas = F_sint(baseline) - F_sint(gauss)   (o que o treino com recusa conseguiu)
       redução nas reais      = F_real(baseline) - F_real(gauss)   (o que chegou às imagens de verdade)
       transferência          = redução nas reais / redução nas sintéticas
     Se a hipótese vale, a transferência é baixa no cenário 2 e alta nos cenários em que a recusa funcionou.
     Na linha de base (que nunca viu sintéticas), F_sint perto de F_real indica um banco fiel.

Uso (na pasta do projeto):
    PYTHONDONTWRITEBYTECODE=1 python diagnosticar_banco_gaussiano.py CHECKPOINT [CHECKPOINT ...]
    PYTHONDONTWRITEBYTECODE=1 python diagnosticar_banco_gaussiano.py --resumo     # só agrega os JSONs
Sugestão: baseline e gauss dos oito cenários, uma seed:
    PYTHONDONTWRITEBYTECODE=1 python diagnosticar_banco_gaussiano.py \\
        resultados/checkpoints/checkpoint_{baseline,gauss}_cenario?_*seed1997_*.pt | tee banco_1997.txt

Saída: <saida>/banco_<execução>.json, resumo por execução e, ao final, a tabela de transferência por cenário.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

PASTA = os.path.dirname(os.path.abspath(__file__))


def um_checkpoint(caminho, pasta_saida, max_por_classe, semente):
    import numpy as np
    import torch
    import torch.nn.functional as F
    ck = torch.load(caminho, map_location="cpu", weights_only=False)
    cfg = dict(ck["configuracao"])
    nome_orig = os.path.splitext(os.path.basename(cfg.get("_arquivo_config", "config_desconhecido.json")))[0]
    nome_orig = nome_orig[len("config_"):] if nome_orig.startswith("config_") else nome_orig
    pasta_cfg = os.path.join(pasta_saida, "configs")
    os.makedirs(pasta_cfg, exist_ok=True)
    cfg_tmp = os.path.join(pasta_cfg, f"config_{nome_orig}_banco.json")
    with open(cfg_tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    sys.argv = [os.path.join(PASTA, "cil_nova_estrategia_2.py"), "--config", cfg_tmp]
    sys.path.insert(0, PASTA)
    import cil_nova_estrategia_2 as B
    from pseudo_negativos_cil import BancoGaussianas, coletar_phi_por_classe

    if bool(B.CFG_TREINO.get("adapter_compartilhado", False)):
        raise SystemExit("Não se aplica ao adapter_compartilhado.")
    C = B.CLASSES_POR_TAREFA
    T = len(ck["adapters_state_dicts"])
    B.NUM_TASKS, B.NUM_CLASSES_TOTAIS = T, T * C
    usa_relu = bool(B.CFG_PN.get("relu", True))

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

    # --- banco salvo
    est = ck.get("banco_gaussianas")
    if not est or not est.get("mu"):
        raise SystemExit("Checkpoint sem banco de gaussianas.")
    banco = BancoGaussianas(int(ck["dim_embedding"]), rank=int(est["rank"]), encolhimento=float(est["encolhimento"]),
                            device=B.DEVICE)
    for c in est["mu"]:
        banco.mu[c] = est["mu"][c].to(B.DEVICE)
        banco.U[c] = est["U"][c].to(B.DEVICE)
        banco.e[c] = est["e"][c].to(B.DEVICE)
        banco.s2[c] = float(est["s2"][c])
        banco.n[c] = int(est["n"][c])
    banco._pilha = None

    # --- features reais por classe (treino e teste)
    identidade = B.BackboneIdentidade().to(B.DEVICE)
    real_tr, real_te = {}, {}
    for t in range(T):
        cls = list(range(t * C, (t + 1) * C))
        real_tr.update(coletar_phi_por_classe(backbone, loaders_treino[t], cls, B.DEVICE))
    real_te.update(coletar_phi_por_classe(backbone, loaders_teste_acum[-1], list(range(T * C)), B.DEVICE))

    torch.manual_seed(semente)
    sint = {}
    for c in range(T * C):
        if c not in real_te or c not in banco.mu:
            continue
        n = min(len(real_te[c]), max_por_classe)
        z = banco.amostrar(torch.full((n,), c, dtype=torch.long, device=B.DEVICE))
        sint[c] = F.relu(z) if usa_relu else z

    @torch.no_grad()
    def logits(phi):
        out = []
        for i in range(0, len(phi), 1024):
            out.append(B.calcular_logits_finais(identidade, adapters, fc, lvq, phi[i:i + 1024].to(B.DEVICE),
                                                C, B.ALPHA_LVQ, B.TAU_LVQ).cpu())
        return torch.cat(out).numpy()

    def medidas_funcao(dic, classes):
        phis = torch.cat([dic[c][:max_por_classe] for c in classes])
        y = np.concatenate([[c] * len(dic[c][:max_por_classe]) for c in classes])
        S = logits(phis)
        pred = S.argmax(1)
        tt, tp = y // C, pred // C
        return {"n": int(len(y)), "acc": float((pred == y).mean() * 100),
                "vazamento": float((tp != tt).mean() * 100),
                "frente": float((tp > tt).mean() * 100), "tras": float((tp < tt).mean() * 100)}

    def c2st(a, b, rng):
        """Acurácia de uma regressão logística separando a (sintético) de b (real), metade para teste."""
        from sklearn.linear_model import LogisticRegression
        n = min(len(a), len(b))
        if n < 10:
            return float("nan")
        ia, ib = rng.permutation(len(a))[:n], rng.permutation(len(b))[:n]
        X = np.concatenate([a[ia], b[ib]])
        y = np.concatenate([np.ones(n), np.zeros(n)])
        p = rng.permutation(2 * n)
        X, y = X[p], y[p]
        h = n
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X[:h], y[:h])
        return float((clf.predict(X[h:]) == y[h:]).mean() * 100)

    rng = np.random.RandomState(semente)
    por_tarefa = []
    for t in range(T):
        cls = [c for c in range(t * C, (t + 1) * C) if c in sint]
        if not cls:
            continue
        cos_med, razao_norma, zeros_r, zeros_s = [], [], [], []
        for c in cls:
            r, s = real_tr[c].float(), sint[c].float()
            cos_med.append(float(F.cosine_similarity(r.mean(0, keepdim=True), s.mean(0, keepdim=True)).item()))
            razao_norma.append(float(s.norm(dim=1).mean() / r.norm(dim=1).mean()))
            zeros_r.append(float((r == 0).float().mean()))
            zeros_s.append(float((s == 0).float().mean()))
        a = torch.cat([sint[c] for c in cls]).cpu().numpy()
        b = torch.cat([real_te[c] for c in cls]).cpu().numpy()
        reg = {"tarefa": t,
               "cos_medias": float(np.mean(cos_med)), "razao_normas": float(np.mean(razao_norma)),
               "zeros_real": float(np.mean(zeros_r) * 100), "zeros_sintetico": float(np.mean(zeros_s) * 100),
               "c2st_sintetico_vs_real_teste": c2st(a, b, rng),
               "real_teste": medidas_funcao(real_te, cls),
               "real_treino": medidas_funcao(real_tr, cls),
               "sintetico": medidas_funcao(sint, cls)}
        por_tarefa.append(reg)

    antigas = [p for p in por_tarefa if p["tarefa"] < T - 1]     # a última tarefa não pode vazar para a frente

    def media(chave, sub):
        return float(np.average([p[chave][sub] for p in antigas], weights=[p[chave]["n"] for p in antigas]))

    geral = {k: {s: media(k, s) for s in ("acc", "vazamento", "frente", "tras")}
             for k in ("real_teste", "real_treino", "sintetico")}
    geral.update({"cos_medias": float(np.mean([p["cos_medias"] for p in por_tarefa])),
                  "razao_normas": float(np.mean([p["razao_normas"] for p in por_tarefa])),
                  "zeros_real": float(np.mean([p["zeros_real"] for p in por_tarefa])),
                  "zeros_sintetico": float(np.mean([p["zeros_sintetico"] for p in por_tarefa])),
                  "c2st": float(np.nanmean([p["c2st_sintetico_vs_real_teste"] for p in por_tarefa]))})

    nome = os.path.splitext(os.path.basename(caminho))[0].replace("checkpoint_", "")
    m = re.match(r"(\w+?)_cenario(\d+)_", nome)
    saida = {"checkpoint": os.path.abspath(caminho), "execucao": nome, "braco": m.group(1) if m else None,
             "cenario": int(m.group(2)) if m else None, "seed": B.SEED, "dataset": B.CFG_DATASET["nome"],
             "backbone": B.BACKBONE, "relu_nas_sinteticas": usa_relu, "posto_banco": int(est["rank"]),
             "imagens_treino_por_classe_mediana": float(np.median([len(v) for v in real_tr.values()])),
             "geral_tarefas_antigas": geral, "por_tarefa": por_tarefa,
             "nota": "Exploratório, pós hoc. Notas de cosseno sem padronização; modelo final."}
    os.makedirs(pasta_saida, exist_ok=True)
    arq = os.path.join(pasta_saida, f"banco_{nome}.json")
    with open(arq, "w", encoding="utf-8") as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)

    print(f"\n### {nome}  (ReLU nas sintéticas: {usa_relu}; posto {est['rank']}; "
          f"{saida['imagens_treino_por_classe_mediana']:.0f} imagens de treino por classe)")
    print(f"  features: cosseno entre médias {geral['cos_medias']:.3f} | normas sint/real {geral['razao_normas']:.2f} | "
          f"zeros real {geral['zeros_real']:.1f}% sint {geral['zeros_sintetico']:.1f}% | "
          f"classificador separa sint de real: {geral['c2st']:.1f}%")
    print(f"  tarefas antigas (todas menos a última):   {'acc':>6s} {'vaz':>6s} {'frente':>7s} {'trás':>6s}")
    for k, rot in (("real_teste", "reais, teste"), ("real_treino", "reais, treino"), ("sintetico", "sintéticas")):
        g = geral[k]
        print(f"    {rot:38s} {g['acc']:6.1f} {g['vazamento']:6.1f} {g['frente']:7.1f} {g['tras']:6.1f}")
    print(f"  [JSON] {arq}")


def resumo(pasta_saida):
    import numpy as np
    R = {}
    for f in sorted(glob.glob(os.path.join(pasta_saida, "banco_*.json"))):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        R.setdefault((d["cenario"], d["braco"]), []).append(d)
    if not R:
        print("Nenhum JSON encontrado em", pasta_saida)
        return
    g = lambda c, b, k, s: float(np.mean([d["geral_tarefas_antigas"][k][s] for d in R[(c, b)]]))
    print("\n" + "=" * 110)
    print("Vazamento para a frente das tarefas antigas (% das imagens), modelo final, média das execuções disponíveis")
    print(f"{'cen':>3s} | {'baseline: real':>14s} {'sint':>6s} | {'gauss: real':>11s} {'sint':>6s} | "
          f"{'redução real':>12s} {'redução sint':>12s} {'transferência':>13s} | {'separa sint/real':>16s}")
    for c in sorted({k[0] for k in R}):
        if (c, "baseline") not in R or (c, "gauss") not in R:
            continue
        br, bs = g(c, "baseline", "real_teste", "frente"), g(c, "baseline", "sintetico", "frente")
        gr, gs = g(c, "gauss", "real_teste", "frente"), g(c, "gauss", "sintetico", "frente")
        red_r, red_s = br - gr, bs - gs
        transf = red_r / red_s if abs(red_s) > 1e-9 else float("nan")
        sep = float(np.mean([d["geral_tarefas_antigas"]["c2st"] for d in R[(c, "gauss")]]))
        print(f"{c:3d} | {br:14.1f} {bs:6.1f} | {gr:11.1f} {gs:6.1f} | {red_r:12.1f} {red_s:12.1f} {transf:13.2f} | {sep:15.1f}%")
    print("transferência = (redução do vazamento para a frente nas imagens reais) / (redução nas sintéticas), "
          "de baseline para gauss. Perto de 1: o que o adapter aprendeu a recusar nas sintéticas vale para as reais.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--saida", default=os.path.join(PASTA, "resultados", "diag_banco"))
    ap.add_argument("--max-por-classe", type=int, default=200)
    ap.add_argument("--semente", type=int, default=0)
    ap.add_argument("--resumo", action="store_true")
    ap.add_argument("--um", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.um:
        um_checkpoint(args.checkpoints[0], args.saida, args.max_por_classe, args.semente)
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
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--um", "--saida", args.saida,
                                "--max-por-classe", str(args.max_por_classe), "--semente", str(args.semente), ck])
            if r.returncode != 0:
                falhas.append(ck)
        if falhas:
            print("\nFalharam:\n  " + "\n  ".join(falhas))
    resumo(args.saida)


if __name__ == "__main__":
    main()
