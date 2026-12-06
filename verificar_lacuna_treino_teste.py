#!/usr/bin/env python3
"""
[Diagnóstico pós-fase C, 06/12/2026] Os adapters mais tardios concentram mais as notas das próprias imagens de
treino? E reivindicam mais as imagens das tarefas antigas?

Observação de partida (ImageNet-R, ViT, seed 1997): para adapters treinados, a razão entre o desvio padrão da
nota vencedora no TESTE da própria tarefa e no seu TREINO cresce com o índice da tarefa (Gauss, cosseno: de
1,5 a 2,5), enquanto fica perto de 1,0 para o NCM. Se isso se repetir, seria outra face da inflação competitiva
(Proposição 3 do artigo): para vencer mais classes antigas, cada adapter novo empurra as próprias imagens de
treino para notas altas e concentradas, e isso não se repete no teste.

Nada é treinado: os checkpoints já salvos são recarregados, com a mesma partição de classes, a mesma divisão
treino/validação e o mesmo cache de phi das execuções (mesma rotina do reavaliar_mahalanobis.py). Exploratório,
pós hoc.

Para cada tarefa k, com notas de cosseno (sem padronizar):
  - nota vencedora M_k nas imagens de TREINO da tarefa k: média e desvio padrão;
  - M_k nas imagens de TESTE da tarefa k: média e desvio padrão;
  - razao_dp = desvio(teste) / desvio(treino);  lacuna = (média treino - média teste) / desvio(teste);
  - acurácia DENTRO da tarefa k (decisão restrita às classes de k) no treino e no teste;
  - reivindicação de k sobre as imagens de teste das tarefas MAIS ANTIGAS (média de M_k), e a fração delas
    em que M_k vence todas as tarefas anteriores a k (o "roubo potencial" do adapter k).
Por execução: correlação de Spearman entre k e cada uma dessas grandezas.

Previsões (se a observação vale): para baseline e gauss, Spearman(k, razao_dp) > 0 e Spearman(k, lacuna) > 0;
para o NCM, ~0. Spearman(k, reivindicação sobre as antigas) > 0 para baseline (Proposições 2 e 3).
Opcional (--mahalanobis): as mesmas razões para a cabeça Mahalanobis (mais lento).

Uso (na pasta do projeto):
    PYTHONDONTWRITEBYTECODE=1 python verificar_lacuna_treino_teste.py CHECKPOINT [CHECKPOINT ...]
    PYTHONDONTWRITEBYTECODE=1 python verificar_lacuna_treino_teste.py --resumo      # só agrega os JSONs já feitos

Exemplo, oito cenários, uma seed:
    PYTHONDONTWRITEBYTECODE=1 python verificar_lacuna_treino_teste.py \\
        resultados/checkpoints/checkpoint_{ncm,baseline,gauss}_cenario?_*seed1997_*.pt | tee lacuna_1997.txt

Saída: <saida>/lacuna_<execução>.json (um por checkpoint), resumo por execução no terminal e, ao final (ou com
--resumo), uma tabela por cenário e braço com as correlações médias.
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


def um_checkpoint(caminho, pasta_saida, com_mahalanobis):
    import numpy as np
    import torch
    ck = torch.load(caminho, map_location="cpu", weights_only=False)
    cfg = dict(ck["configuracao"])
    nome_orig = os.path.splitext(os.path.basename(cfg.get("_arquivo_config", "config_desconhecido.json")))[0]
    nome_orig = nome_orig[len("config_"):] if nome_orig.startswith("config_") else nome_orig
    pasta_cfg = os.path.join(pasta_saida, "configs")
    os.makedirs(pasta_cfg, exist_ok=True)
    cfg_tmp = os.path.join(pasta_cfg, f"config_{nome_orig}_lacuna.json")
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

    def acc_dentro(S, y, k):
        return float((S[:, k * C:(k + 1) * C].argmax(1) + k * C == y).mean() * 100)

    por_tarefa = []
    for k in range(T):
        S_tr, y_tr = Str[k]
        m_tr = venc(S_tr, k)
        S_k = Ste[tte == k]
        m_te = venc(S_k, k)
        reg = {"tarefa": k, "n_treino": int(len(y_tr)), "n_teste": int(len(m_te)),
               "media_treino": float(m_tr.mean()), "dp_treino": float(m_tr.std(ddof=1)),
               "media_teste": float(m_te.mean()), "dp_teste": float(m_te.std(ddof=1)),
               "acc_dentro_treino": acc_dentro(S_tr, y_tr, k), "acc_dentro_teste": acc_dentro(S_k, yte[tte == k], k)}
        reg["razao_dp"] = reg["dp_teste"] / max(reg["dp_treino"], 1e-12)
        reg["lacuna"] = (reg["media_treino"] - reg["media_teste"]) / max(reg["dp_teste"], 1e-12)
        reg["lacuna_acc_dentro"] = reg["acc_dentro_treino"] - reg["acc_dentro_teste"]
        antigas = tte < k
        if antigas.any():
            S_a = Ste[antigas]
            m_k = venc(S_a, k)
            m_ant = np.max(np.stack([venc(S_a, j) for j in range(k)]), axis=0)
            reg["reivindicacao_antigas"] = float(m_k.mean())
            reg["fracao_antigas_vencidas"] = float((m_k > m_ant).mean() * 100)
        else:
            reg["reivindicacao_antigas"] = None
            reg["fracao_antigas_vencidas"] = None
        por_tarefa.append(reg)

    if com_mahalanobis:
        cab = CM.CabecaMahalanobis(B)
        for t in range(T):
            cab.ajustar_tarefa(t, adapters[t], backbone, loaders_treino[t])
        phi_te_all, lb = CM._phi_e_rotulos(backbone, loaders_teste_acum[-1], B.DEVICE)
        Smah = cab.notas(adapters, phi_te_all).cpu().numpy().astype(float)
        lb = lb.numpy()
        for k in range(T):
            m_te = Smah[lb // C == k][:, k * C:(k + 1) * C].max(1)
            mu_tr, sd_tr = cab.stats[k]
            por_tarefa[k]["mah_razao_dp"] = float(m_te.std(ddof=1) / sd_tr)
            por_tarefa[k]["mah_lacuna"] = float((mu_tr - m_te.mean()) / m_te.std(ddof=1))

    ks = list(range(T))
    corr = {}
    for chave in ("media_treino", "media_teste", "razao_dp", "lacuna", "lacuna_acc_dentro", "mah_razao_dp", "mah_lacuna"):
        if chave in por_tarefa[0]:
            corr[chave] = spearman(ks, [p[chave] for p in por_tarefa])
    ks2 = [p["tarefa"] for p in por_tarefa if p["reivindicacao_antigas"] is not None]
    corr["reivindicacao_antigas"] = spearman(ks2, [p["reivindicacao_antigas"] for p in por_tarefa if p["tarefa"] in ks2])
    corr["fracao_antigas_vencidas"] = spearman(ks2, [p["fracao_antigas_vencidas"] for p in por_tarefa if p["tarefa"] in ks2])

    nome = os.path.splitext(os.path.basename(caminho))[0].replace("checkpoint_", "")
    m = re.match(r"(\w+?)_cenario(\d+)_", nome)
    saida = {"checkpoint": os.path.abspath(caminho), "execucao": nome, "braco": m.group(1) if m else None,
             "cenario": int(m.group(2)) if m else None, "seed": B.SEED, "dataset": B.CFG_DATASET["nome"],
             "backbone": B.BACKBONE, "num_tasks": T, "classes_por_tarefa": C,
             "por_tarefa": por_tarefa, "spearman_com_indice_da_tarefa": corr,
             "nota": "Exploratório, pós hoc. Notas de cosseno sem padronização."}
    os.makedirs(pasta_saida, exist_ok=True)
    arq = os.path.join(pasta_saida, f"lacuna_{nome}.json")
    with open(arq, "w", encoding="utf-8") as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)

    print(f"\n### {nome}")
    print(f"  {'tarefa':>6s} {'n_tr':>6s} {'med_tr':>7s} {'dp_tr':>6s} {'med_te':>7s} {'dp_te':>6s} {'razao':>6s} "
          f"{'lacuna':>7s} {'acc_tr':>7s} {'acc_te':>7s} {'reiv_ant':>8s} {'%venc':>6s}")
    for p in por_tarefa:
        ra = "" if p["reivindicacao_antigas"] is None else f"{p['reivindicacao_antigas']:8.3f}"
        fv = "" if p["fracao_antigas_vencidas"] is None else f"{p['fracao_antigas_vencidas']:6.1f}"
        print(f"  {p['tarefa']:6d} {p['n_treino']:6d} {p['media_treino']:7.3f} {p['dp_treino']:6.3f} "
              f"{p['media_teste']:7.3f} {p['dp_teste']:6.3f} {p['razao_dp']:6.2f} {p['lacuna']:7.2f} "
              f"{p['acc_dentro_treino']:7.1f} {p['acc_dentro_teste']:7.1f} {ra:>8s} {fv:>6s}")
    print("  Spearman com o índice da tarefa: " + ", ".join(f"{k} {v:+.2f}" for k, v in corr.items()))
    print(f"  [JSON] {arq}")


def resumo(pasta_saida):
    import numpy as np
    linhas = {}
    for f in sorted(glob.glob(os.path.join(pasta_saida, "lacuna_*.json"))):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        linhas.setdefault((d["cenario"], d["braco"]), []).append(d)
    if not linhas:
        print("Nenhum JSON encontrado em", pasta_saida)
        return
    chaves = ("razao_dp", "lacuna", "lacuna_acc_dentro", "media_treino", "media_teste", "reivindicacao_antigas",
              "fracao_antigas_vencidas")
    print("\n" + "=" * 118)
    print("Correlação de Spearman entre o índice da tarefa e cada grandeza: média sobre as execuções "
          "(entre colchetes: execuções com correlação > 0 / total)")
    print(f"{'cen':>3s} {'braço':9s} " + " ".join(f"{c[:15]:>15s}" for c in chaves))
    for (c, b), ds in sorted(linhas.items(), key=lambda x: (x[0][0] or 0, str(x[0][1]))):
        cel = []
        for ch in chaves:
            v = np.array([d["spearman_com_indice_da_tarefa"].get(ch, np.nan) for d in ds], float)
            v = v[~np.isnan(v)]
            cel.append(f"{v.mean():+.2f} [{int((v > 0).sum())}/{len(v)}]" if len(v) else "--")
        print(f"{c:3d} {b:9s} " + " ".join(f"{x:>15s}" for x in cel))
    print("razao_dp = desvio da nota vencedora no teste / no treino da própria tarefa; lacuna = (média treino - média "
          "teste) / desvio teste; lacuna_acc_dentro = acurácia dentro da tarefa, treino - teste; reivindicacao_antigas"
          " = nota média do adapter k nas imagens de teste das tarefas anteriores; fracao_antigas_vencidas = % dessas"
          " imagens em que o adapter k supera todos os anteriores.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--saida", default=os.path.join(PASTA, "resultados", "lacuna_treino_teste"))
    ap.add_argument("--mahalanobis", action="store_true", help="calcula também as razões da cabeça Mahalanobis")
    ap.add_argument("--resumo", action="store_true", help="só agrega os JSONs já existentes em --saida")
    ap.add_argument("--um", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.um:
        um_checkpoint(args.checkpoints[0], args.saida, args.mahalanobis)
        return
    if not args.resumo:
        falhas = []
        for ck in args.checkpoints:
            if "adapter_compartilhado" in os.path.basename(ck):
                print(f"[pulado] {ck}: adapter_compartilhado")
                continue
            if not os.path.exists(ck):
                print(f"[não encontrado] {ck}")
                falhas.append(ck)
                continue
            cmd = [sys.executable, os.path.abspath(__file__), "--um", "--saida", args.saida, ck]
            if args.mahalanobis:
                cmd.insert(3, "--mahalanobis")
            if subprocess.run(cmd).returncode != 0:
                falhas.append(ck)
        if falhas:
            print("\nFalharam:\n  " + "\n  ".join(falhas))
    resumo(args.saida)


if __name__ == "__main__":
    main()
