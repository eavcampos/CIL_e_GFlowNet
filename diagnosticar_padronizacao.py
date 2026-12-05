#!/usr/bin/env python3
"""
[Diagnóstico pós-fase C, 04/12/2026] Por que a padronização derruba a cabeça Mahalanobis no VTAB?

Recalcula, a partir de checkpoints JÁ SALVOS e sem treinar nada, a cabeça Mahalanobis e as notas de cosseno,
e compara várias formas de padronizar as notas. Não muda nenhum resultado da fase C: é uma análise
exploratória, pós hoc.

Hipóteses testadas
  H1 (estimação): mu_k e sigma_k são calculados nas MESMAS imagens de treino usadas para estimar a covariância
     da cabeça. Com poucas imagens por classe, as distâncias dentro da amostra saem menores e menos espalhadas
     que no teste; sigma_k fica pequeno demais e a padronização distorce a comparação entre tarefas.
     Teste: ajustar a cabeça em parte do treino e calcular mu_k, sigma_k na parte que ficou de fora
     (variante z_fora). Se H1 vale, z_fora recupera boa parte da queda.
  H2 (a escala é sinal): no VTAB cada tarefa é um dataset diferente; a diferença de nível das notas entre
     tarefas informa o domínio da imagem, e padronizar apaga essa informação. Teste: padronizar com mu_k,
     sigma_k calculados nas imagens de TESTE da própria tarefa (variante z_oraculo; só diagnóstico, usa o
     teste). Se mesmo com as estatísticas "certas" a padronização piora, H2 vale.
  Decomposição: só subtrair mu_k (centra) e só dividir por sigma_k (escala) mostram qual parte prejudica.

Variantes (cabeça Mahalanobis = mah; cosseno = cos)
  bruta      notas sem padronizar
  z_treino   (nota - mu_k)/sigma_k, mu_k e sigma_k no treino (é o que a fase C reporta como mah_p / acc_p)
  z_fora     mah: cabeça ajustada em (1-f) do treino de cada classe, mu_k e sigma_k na fração f restante
  z_oraculo  mu_k e sigma_k nas imagens de teste da própria tarefa (DIAGNÓSTICO, não é um método válido)
  centra     nota - mu_k (treino)
  escala     nota / sigma_k (treino)

Uso (na pasta do projeto, com os mesmos dados e cache de phi das execuções):
    PYTHONDONTWRITEBYTECODE=1 python diagnosticar_padronizacao.py CHECKPOINT [CHECKPOINT ...]
    PYTHONDONTWRITEBYTECODE=1 python diagnosticar_padronizacao.py --fracao-fora 0.2 --saida resultados/diag_padronizacao CK...

Sugestão: os checkpoints de NCM, baseline e gauss do cenário 8 (VTAB). O NCM é o caso mais limpo: o Adapter é a
identidade, então nada foi treinado e qualquer efeito vem só da cabeça e da padronização. Para comparar, rode
também um cenário em que a padronização da cabeça ajuda (por exemplo cenário 5, ImageNet-R).

Saída: <saida>/diag_padronizacao_<execução>.json (um por checkpoint) e um resumo no terminal.
"""
import argparse
import json
import os
import subprocess
import sys

PASTA = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------------------------------------
def metricas(S, lb, C, T):
    import numpy as np
    pred = S.argmax(1)
    tt, tp = lb // C, pred // C
    L = np.zeros((T, T))
    for i in range(T):
        m = tt == i
        if m.any():
            L[i] = np.bincount(tp[m], minlength=T)[:T] / m.sum()
    sup = [L[i, j] for i in range(T) for j in range(T) if j > i]
    inf = [L[i, j] for i in range(T) for j in range(T) if j < i]
    # acurácia com oráculo de tarefa: decisão restrita às classes da tarefa verdadeira
    bloco = np.stack([S[n, tt[n] * C:(tt[n] + 1) * C] for n in range(len(lb))])
    orac = (bloco.argmax(1) + tt * C == lb).mean()
    return {"acc": 100 * float((pred == lb).mean()), "vazamento": 100 * float((tp != tt).mean()),
            "orac": 100 * float(orac), "F": 100 * float(np.mean(sup)) if sup else 0.0,
            "B": 100 * float(np.mean(inf)) if inf else 0.0, "matriz": (100 * L).round(2).tolist()}


def padronizar(S, stats, C, modo):
    import numpy as np
    mu = np.repeat([m for m, _ in stats], C)[: S.shape[1]]
    sd = np.repeat([s for _, s in stats], C)[: S.shape[1]]
    if modo == "z":
        return (S - mu) / sd
    if modo == "centra":
        return S - mu
    if modo == "escala":
        return S / sd
    raise ValueError(modo)


def stats_vencedora_teste(S, lb, C, T):
    """mu_k, sigma_k da nota vencedora da tarefa k nas imagens de teste da própria tarefa k."""
    import numpy as np
    tt = lb // C
    out = []
    for k in range(T):
        v = S[tt == k][:, k * C:(k + 1) * C].max(1)
        out.append((float(v.mean()), float(v.std(ddof=1)) + 1e-8))
    return out


# ---------------------------------------------------------------------------------------------------------
# Um checkpoint (roda em processo próprio, com o config gravado no checkpoint)
# ---------------------------------------------------------------------------------------------------------
def um_checkpoint(caminho, pasta_saida, fracao_fora):
    import numpy as np
    import torch
    ck = torch.load(caminho, map_location="cpu", weights_only=False)
    cfg = dict(ck["configuracao"])
    nome_orig = os.path.splitext(os.path.basename(cfg.get("_arquivo_config", "config_desconhecido.json")))[0]
    nome_orig = nome_orig[len("config_"):] if nome_orig.startswith("config_") else nome_orig
    pasta_cfg = os.path.join(pasta_saida, "configs")
    os.makedirs(pasta_cfg, exist_ok=True)
    cfg_tmp = os.path.join(pasta_cfg, f"config_{nome_orig}_diag.json")
    with open(cfg_tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    sys.argv = [os.path.join(PASTA, "cil_nova_estrategia_2.py"), "--config", cfg_tmp]
    sys.path.insert(0, PASTA)
    import cil_nova_estrategia_2 as B
    import cabeca_mahalanobis as CM
    from bracos_sem_adapter import _encolher_e_normalizar

    if bool(B.CFG_TREINO.get("adapter_compartilhado", False)):
        raise SystemExit("Não se aplica ao adapter_compartilhado.")
    C = B.CLASSES_POR_TAREFA
    T = len(ck["adapters_state_dicts"])
    B.NUM_TASKS, B.NUM_CLASSES_TOTAIS = T, T * C

    # --- dados, partição e loaders: idênticos aos da execução original (mesma rotina do reavaliar_mahalanobis)
    train_set, test_set = B.carregar_dataset_base(B.CFG_DATASET)
    tarefas = ck["tarefas_classes_originais"]
    recalc = B.montar_particao_tarefas(len(train_set.classes), T, C, B.SEED, ordem=B.ORDEM_CLASSES)
    if [list(t) for t in recalc] != [list(t) for t in tarefas]:
        raise SystemExit("A partição de classes recalculada não bate com a do checkpoint; diagnóstico abortado.")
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
    stats_cos_treino = [tuple(s) for s in ck["estatisticas_score_por_tarefa"]]

    # --- imagens de treino por classe
    n_por_classe = []
    phis_treino = []
    for t in range(T):
        phi, y = CM._phi_e_rotulos(backbone, loaders_treino[t], B.DEVICE)
        phis_treino.append((phi, y.to(B.DEVICE)))
        n_por_classe += [int((y == c).sum()) for c in range(t * C, (t + 1) * C)]

    # --- cosseno
    lg, lbc = B.coletar_logits(backbone, adapters, fc, lvq, loaders_teste_acum[-1])
    lg, lbc = np.asarray(lg, float), np.asarray(lbc)
    stats_cos_or = stats_vencedora_teste(lg, lbc, C, T)
    cos = {"bruta": metricas(lg, lbc, C, T),
           "z_treino": metricas(padronizar(lg, stats_cos_treino, C, "z"), lbc, C, T),
           "z_oraculo": metricas(padronizar(lg, stats_cos_or, C, "z"), lbc, C, T),
           "centra": metricas(padronizar(lg, stats_cos_treino, C, "centra"), lbc, C, T),
           "escala": metricas(padronizar(lg, stats_cos_treino, C, "escala"), lbc, C, T)}

    # --- cabeça Mahalanobis, ajuste original (todo o treino de cada tarefa)
    cab = CM.CabecaMahalanobis(B)
    for t in range(T):
        cab.ajustar_tarefa(t, adapters[t], backbone, loaders_treino[t])
    phi_te_all, lb = CM._phi_e_rotulos(backbone, loaders_teste_acum[-1], B.DEVICE)
    S = cab.notas(adapters, phi_te_all).cpu().numpy().astype(float)
    lb = lb.numpy()
    stats_mah_treino = list(cab.stats)
    stats_mah_or = stats_vencedora_teste(S, lb, C, T)

    # --- cabeça ajustada em (1-f) do treino; mu_k, sigma_k na fração f que ficou de fora
    cab_f = CM.CabecaMahalanobis(B)
    rng = np.random.RandomState(B.SEED + 11)
    with torch.no_grad():
        for t in range(T):
            phi, y = phis_treino[t]
            z = cab_f._z(adapters[t], phi)
            idx_fora, mus, invs = [], [], []
            for c in range(t * C, (t + 1) * C):
                idx = torch.nonzero(y == c).flatten().cpu().numpy()
                rng.shuffle(idx)
                n_fora = int(round(fracao_fora * len(idx)))
                n_fora = min(max(n_fora, 2), len(idx) - 2)
                idx_fora += idx[:n_fora].tolist()
                x = z[torch.as_tensor(idx[n_fora:], device=z.device)]
                cov = _encolher_e_normalizar(torch.cov(x.T), cab_f.hp["alpha1"], cab_f.hp["alpha2"])
                mus.append(x.mean(0).float())
                invs.append(torch.linalg.pinv(cov).float().cpu())
            cab_f.medias.append(torch.stack(mus))
            cab_f.inversas.append(torch.stack(invs))
            venc = cab_f._notas_tarefa(t, z[torch.as_tensor(idx_fora, device=z.device)]).max(1).values
            cab_f.stats.append((float(venc.mean()), float(venc.std()) + 1e-8))
    S_f = cab_f.notas(adapters, phi_te_all).cpu().numpy().astype(float)

    mah = {"bruta": metricas(S, lb, C, T),
           "z_treino": metricas(padronizar(S, stats_mah_treino, C, "z"), lb, C, T),
           "bruta_ajuste_parcial": metricas(S_f, lb, C, T),
           "z_fora": metricas(padronizar(S_f, cab_f.stats, C, "z"), lb, C, T),
           "z_oraculo": metricas(padronizar(S, stats_mah_or, C, "z"), lb, C, T),
           "centra": metricas(padronizar(S, stats_mah_treino, C, "centra"), lb, C, T),
           "escala": metricas(padronizar(S, stats_mah_treino, C, "escala"), lb, C, T)}

    por_tarefa = []
    for k in range(T):
        mt, st = stats_mah_treino[k]
        mo, so = stats_mah_or[k]
        mf, sf = cab_f.stats[k]
        ct, cs = stats_cos_treino[k]
        co, cso = stats_cos_or[k]
        ns = n_por_classe[k * C:(k + 1) * C]
        por_tarefa.append({
            "tarefa": k, "imagens_treino_por_classe_min": min(ns), "imagens_treino_por_classe_mediana": float(np.median(ns)),
            "mah_mu_treino": mt, "mah_sigma_treino": st, "mah_mu_fora": mf, "mah_sigma_fora": sf,
            "mah_mu_teste": mo, "mah_sigma_teste": so,
            "mah_razao_sigma_teste_treino": so / st,
            "mah_z_medio_teste_proprio": (mo - mt) / st,   # onde cai a imagem de teste típica, em sigmas do treino
            "cos_mu_treino": ct, "cos_sigma_treino": cs, "cos_mu_teste": co, "cos_sigma_teste": cso,
            "cos_razao_sigma_teste_treino": cso / cs,
            "cos_z_medio_teste_proprio": (co - ct) / cs})

    nome = os.path.splitext(os.path.basename(caminho))[0].replace("checkpoint_", "")
    saida = {"checkpoint": os.path.abspath(caminho), "execucao": nome, "seed": B.SEED,
             "dataset": B.CFG_DATASET["nome"], "backbone": B.BACKBONE, "num_tasks": T, "classes_por_tarefa": C,
             "fracao_fora": fracao_fora, "hiperparametros_cabeca": cab.hp,
             "cosseno": cos, "mahalanobis": mah, "por_tarefa": por_tarefa,
             "nota": "Exploratório, pós hoc. z_oraculo usa as imagens de teste e serve só de diagnóstico."}
    os.makedirs(pasta_saida, exist_ok=True)
    arq = os.path.join(pasta_saida, f"diag_padronizacao_{nome}.json")
    with open(arq, "w", encoding="utf-8") as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)

    # --- resumo deste checkpoint
    print(f"\n### {nome}")
    print(f"imagens de treino por classe: mín {min(n_por_classe)}, mediana {np.median(n_por_classe):.0f}, "
          f"máx {max(n_por_classe)} (d = {B.DIM_EMBEDDING})")
    for rot, bloco in (("cosseno", cos), ("Mahalanobis", mah)):
        print(f"\n  {rot:12s} {'acc':>6s} {'vaz':>6s} {'orac':>6s} {'F':>6s} {'B':>6s}")
        for v, m in bloco.items():
            print(f"  {v:22s} {m['acc']:6.2f} {m['vazamento']:6.2f} {m['orac']:6.2f} {m['F']:6.2f} {m['B']:6.2f}")
    print(f"\n  {'tarefa':>6s} {'n/cl':>5s} | {'mah: mu_tr':>10s} {'sd_tr':>7s} {'mu_te':>9s} {'sd_te':>7s} "
          f"{'sd_te/tr':>8s} {'z_te':>7s} | {'cos: z_te':>9s} {'sd_te/tr':>8s}")
    for p in por_tarefa:
        print(f"  {p['tarefa']:6d} {p['imagens_treino_por_classe_mediana']:5.0f} | {p['mah_mu_treino']:10.2f} "
              f"{p['mah_sigma_treino']:7.2f} {p['mah_mu_teste']:9.2f} {p['mah_sigma_teste']:7.2f} "
              f"{p['mah_razao_sigma_teste_treino']:8.2f} {p['mah_z_medio_teste_proprio']:7.2f} | "
              f"{p['cos_z_medio_teste_proprio']:9.2f} {p['cos_razao_sigma_teste_treino']:8.2f}")
    print(f"\n  [JSON] {arq}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--saida", default=os.path.join(PASTA, "resultados", "diag_padronizacao"))
    ap.add_argument("--fracao-fora", type=float, default=0.2,
                    help="fração do treino de cada classe deixada fora do ajuste da cabeça (variante z_fora)")
    ap.add_argument("--um", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.um:
        um_checkpoint(args.checkpoints[0], args.saida, args.fracao_fora)
        return
    falhas = []
    for ck in args.checkpoints:
        if "adapter_compartilhado" in os.path.basename(ck):
            print(f"[pulado] {ck}: adapter_compartilhado")
            continue
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--um", "--saida", args.saida,
                            "--fracao-fora", str(args.fracao_fora), ck])
        if r.returncode != 0:
            falhas.append(ck)
    if falhas:
        print("\nFalharam:\n  " + "\n  ".join(falhas))
    print("\nLegenda: acc = acurácia final (%); vaz = vazamento; orac = acurácia com oráculo de tarefa; F, B = vazamento "
          "médio para a frente / para trás por par de tarefas. z_te = (mu_teste - mu_treino)/sigma_treino da nota "
          "vencedora nas imagens de teste da própria tarefa; sd_te/tr = sigma_teste/sigma_treino.")


if __name__ == "__main__":
    main()
