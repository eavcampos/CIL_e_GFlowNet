"""
[Fase B, parte 3] Matriz de execuções da fase C, copiada do PLANO_DE_ANALISE.md (Seções 4.1 a 4.4 e 7.9).
É a ÚNICA fonte usada por rodar_fase_c.py (o que rodar) e analisar_fase_c.py (o que esperar e como agrupar).
Se o plano mudar por adendo, este arquivo muda junto, no mesmo commit.
"""

SEEDS_TESTE = [1997, 1998, 1999, 2000, 2001, 2002]          # Seção 4.2
SEEDS_DESENVOLVIMENTO = [1993, 1994, 1995, 1996]
SEEDS_CENARIO1_NUNCA_VISTAS = [1999, 2000, 2001, 2002]      # Seção 7.9
SEED_S1B = 1993                                             # Seção 4.2: só cenários 4-8, só comparação descritiva

# número do cenário -> nome do perfil (perfis/<nome>.json)            Seção 4.1
CENARIOS = {
    1: "cenario1_cifar100_inc20_resnet",
    2: "cenario2_imagenet_r_inc20_resnet",
    3: "cenario3_cifar100_inc20_vit",
    4: "cenario4_cifar100_inc5_vit",
    5: "cenario5_imagenet_r_inc20_vit",
    6: "cenario6_imagenet_a_inc20_vit",
    7: "cenario7_omnibenchmark_inc30_vit",
    8: "cenario8_vtab_inc10_vit",
}
DESCRICAO = {
    1: "CIFAR-100, Inc20, ResNet-18", 2: "ImageNet-R, Inc20, ResNet-18", 3: "CIFAR-100, Inc20, ViT-B/16",
    4: "CIFAR-100, Inc5, ViT-B/16", 5: "ImageNet-R, Inc20, ViT-B/16", 6: "ImageNet-A, Inc20, ViT-B/16",
    7: "OmniBenchmark, Inc30, ViT-B/16", 8: "VTAB, Inc10, ViT-B/16",
}
# ordem sugerida para rodar: do mais barato e informativo ao mais caro
ORDEM_SUGERIDA = [1, 5, 3, 4, 6, 8, 2, 7]

# braços -> arquivo de config (config_<braço>.json)
BRACOS_SEM_ADAPTER = ["ncm", "fecam", "gauss_ca"]     # avaliados só com notas originais (Seção 4.3)
BRACOS_BASE = ["ncm", "fecam", "gauss_ca", "baseline", "gauss"]                       # todos os cenários
BRACO_COMPARTILHADO = "adapter_compartilhado"                                        # Seção 4.3.6
CENARIOS_COMPARTILHADO = [1, 2, 3, 5]
BRACOS_ABLACOES = ["margem", "margem_padronizada", "baseline_estatval",              # A4, A1
                   "gauss_lambda025", "gauss_lambda1", "gauss_posto8"]               # A2, A3
CENARIOS_ABLACOES = [4, 5]
BRACOS_S1B = ["ncm", "fecam", "gauss_ca", "baseline", "gauss"]                       # Seção 4.2
CENARIOS_S1B = [4, 5, 6, 7, 8]


def bracos_do_cenario(c):
    b = list(BRACOS_BASE)
    if c in CENARIOS_COMPARTILHADO:
        b.append(BRACO_COMPARTILHADO)
    if c in CENARIOS_ABLACOES:
        b += BRACOS_ABLACOES
    return b


def execucoes_esperadas(cenarios=None, incluir_s1b=True):
    """Lista de (cenário, braço, seed) que o plano exige."""
    cenarios = sorted(CENARIOS) if cenarios is None else cenarios
    lista = [(c, b, s) for c in cenarios for s in SEEDS_TESTE for b in bracos_do_cenario(c)]
    if incluir_s1b:
        lista += [(c, b, SEED_S1B) for c in cenarios if c in CENARIOS_S1B for b in BRACOS_S1B]
    return lista


# Anexo A: acurácia final publicada (%), ViT-B/16-IN21K, seed 1993. None = sem fonte com o mesmo protocolo.
PUBLICADOS = {
    "SimpleCIL": {4: 81.26, 5: 54.55, 6: 48.91, 7: 73.15, 8: 84.38},
    "RanPAC":    {4: 90.62, 5: 77.94, 6: 61.82, 7: None, 8: None},
    "EASE":      {4: 85.80, 5: 76.17, 6: 55.04, 7: 74.85, 8: 93.55},
    "MOS":       {4: 89.25, 5: 77.93, 6: 59.12, 7: 80.05, 8: 92.79},
    "TUNA":      {4: 90.74, 5: 79.42, 6: 64.78, 7: None, 8: None},
}
