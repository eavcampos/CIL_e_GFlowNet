#!/usr/bin/env python3
"""
[Fase B, parte 3] Executor da fase C (execuções de teste do PLANO_DE_ANALISE.md).

Roda, para cada cenário pedido, todos os braços que o plano exige (matriz_execucoes.py), nas seeds de teste
1997-2002. Dentro de um cenário, a ordem é seed por seed: todos os braços de uma seed terminam antes da próxima
seed, para que as comparações pareadas fiquem completas o quanto antes.

O que ele garante:
  - só roda seeds de teste (e a 1993 nos cenários 4-8, com --s1b); recusa as seeds de desenvolvimento;
  - confere que o código é idêntico ao da tag v1.0-teste (documentos e resultados podem mudar depois dela);
  - pula o que já terminou (procura o JSON do resultado), então pode ser interrompido com Ctrl+C e chamado de novo;
  - grava a saída de cada execução em resultados/execucoes/fase_c/ e uma linha por execução em resumo.txt,
    com o commit usado.

Uso (na pasta do projeto):
    python rodar_fase_c.py --listar                       # mostra tudo o que falta, sem rodar nada
    python rodar_fase_c.py --cenarios 1                   # cenário 1 completo (6 seeds, todos os braços)
    python rodar_fase_c.py --cenarios 1,5 --listar
    python rodar_fase_c.py --cenarios 4,5,6,7,8 --s1b     # só a seed 1993 dos braços de S1b
    python rodar_fase_c.py --cenarios 5 --bracos baseline,gauss --seeds 1997
    python rodar_fase_c.py --cenarios 5 --teste --sem-tag # ensaio: seed 1993, 2 épocas, nomes com "_teste"
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import matriz_execucoes as M

PASTA = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(PASTA, "cil_nova_estrategia_2.py")
SAIDA = os.path.join(PASTA, "resultados", "execucoes", "fase_c")
PASTAS_RESULTADOS = [os.path.join(PASTA, "resultados", "results"), os.path.join(PASTA, "resultados", "teste", "results")]
TAG = "v1.0-teste"
EPOCAS_TESTE = 2


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=PASTA, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def conferir_tag(sem_tag):
    """O código usado tem de ser idêntico ao da tag v1.0-teste (Seção 9.1). Commits posteriores que só mudam
    documentos (.md, .tex, .pdf) ou resultados/ são aceitos, como o adendo que registra o hash da tag."""
    commit = git("rev-parse", "HEAD") or "?"
    if sem_tag:
        print(f"[aviso] --sem-tag: o código NÃO foi conferido (commit {commit[:10]}). Use só para ensaio.")
        return commit
    if not git("rev-parse", "-q", "--verify", f"refs/tags/{TAG}"):
        sys.exit(f"ERRO: a tag {TAG} não existe neste repositório. As execuções de teste só podem usar o código "
                 f"congelado (Seção 9.1 do plano). Para um ensaio, use --sem-tag.")
    def so_documento(caminho):
        return caminho.startswith("resultados/") or caminho.endswith((".md", ".tex", ".pdf", ".bib", ".txt"))
    diferentes = [c for c in git("diff", "--name-only", TAG).splitlines() if c and not so_documento(c)]
    novos = [c for c in git("ls-files", "--others", "--exclude-standard").splitlines()
             if c.endswith((".py", ".sh", ".json")) and not so_documento(c)]
    if diferentes:
        sys.exit("ERRO: estes arquivos de código diferem da tag " + TAG + ":\n  " + "\n  ".join(diferentes) +
                 "\nVolte-os à versão da tag (git checkout " + TAG + " -- <arquivo>) antes de rodar.")
    if novos:
        print("[aviso] arquivos de código fora do Git (não usados pelas execuções, mas confira): " + ", ".join(novos))
    return commit


def nome_execucao(braco, cenario, teste):
    return f"{braco}{'_teste' if teste else ''}_{M.CENARIOS[cenario]}"


def json_existente(nome, seed):
    achados = []
    for p in PASTAS_RESULTADOS:
        achados += glob.glob(os.path.join(p, f"results_{nome}_seed{seed}_*.json"))
    return sorted(achados)


def config_para(braco, teste):
    cfg = os.path.join(PASTA, f"config_{braco}.json")
    if not os.path.exists(cfg):
        sys.exit(f"ERRO: {cfg} não encontrado.")
    if not teste:
        return cfg
    pasta = os.path.join(SAIDA, "_configs_teste")
    os.makedirs(pasta, exist_ok=True)
    destino = os.path.join(pasta, f"config_{braco}_teste.json")
    with open(cfg, encoding="utf-8") as f:
        d = json.load(f)
    if int(d.get("treino", {}).get("epochs_por_tarefa", 0)) > 0:
        d["treino"]["epochs_por_tarefa"] = EPOCAS_TESTE
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    return destino


def resumo_do_json(caminho):
    try:
        with open(caminho, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return "JSON ilegível"
    m = d.get("metricas_vazamento_final") or {}
    p = d.get("metricas_vazamento_final_padronizada") or {}
    c = (d.get("cabeca_mahalanobis") or {}).get("metricas_vazamento_final") or {}
    partes = [f"acurácia {100 * m['acc']:.2f}%" if m.get("acc") is not None else "acurácia ?"]
    if p.get("acc") is not None:
        partes.append(f"padronizada {100 * p['acc']:.2f}%")
    if c.get("acc") is not None:
        partes.append(f"Mahalanobis {100 * c['acc']:.2f}%")
    if m.get("vazamento") is not None:
        partes.append(f"vazamento {100 * m['vazamento']:.2f}%")
    return " | ".join(partes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cenarios", default=",".join(map(str, M.ORDEM_SUGERIDA)),
                    help="lista separada por vírgulas, na ordem em que devem rodar (padrão: ordem sugerida)")
    ap.add_argument("--bracos", default=None, help="restringe a estes braços (padrão: todos os do plano)")
    ap.add_argument("--seeds", default=None, help="restringe a estas seeds de teste (padrão: 1997-2002)")
    ap.add_argument("--s1b", action="store_true", help="roda SÓ a seed 1993 dos braços de S1b (cenários 4-8)")
    ap.add_argument("--listar", action="store_true", help="só mostra o que falta, sem rodar")
    ap.add_argument("--refazer", action="store_true", help="roda de novo mesmo que o JSON já exista")
    ap.add_argument("--teste", action="store_true", help=f"ensaio: seed 1993, {EPOCAS_TESTE} épocas, nomes com _teste")
    ap.add_argument("--sem-tag", action="store_true", help="não confere a tag (só para ensaio)")
    args = ap.parse_args()

    cenarios = [int(x) for x in args.cenarios.split(",") if x.strip()]
    for c in cenarios:
        if c not in M.CENARIOS:
            sys.exit(f"ERRO: cenário {c} não existe (1 a 8).")
    filtro_b = set(args.bracos.split(",")) if args.bracos else None

    plano = []
    for c in cenarios:
        if args.teste:
            seeds = [M.SEED_S1B]
            bracos = M.bracos_do_cenario(c)
        elif args.s1b:
            if c not in M.CENARIOS_S1B:
                print(f"[aviso] cenário {c}: S1b só existe nos cenários {M.CENARIOS_S1B}; ignorado.")
                continue
            seeds, bracos = [M.SEED_S1B], M.BRACOS_S1B
        else:
            seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else M.SEEDS_TESTE
            for s in seeds:
                if s not in M.SEEDS_TESTE:
                    sys.exit(f"ERRO: seed {s} não é de teste. Seeds de teste: {M.SEEDS_TESTE} "
                             f"(a 1993 só com --s1b, nos cenários 4-8).")
            bracos = M.bracos_do_cenario(c)
        if filtro_b:
            desconhecidos = filtro_b - set(M.bracos_do_cenario(c))
            if desconhecidos:
                print(f"[aviso] cenário {c}: braços fora do plano para este cenário ignorados: {sorted(desconhecidos)}")
            bracos = [b for b in bracos if b in filtro_b]
        for s in seeds:
            for b in bracos:
                plano.append((c, b, s))

    pendentes, feitos = [], []
    for c, b, s in plano:
        nome = nome_execucao(b, c, args.teste)
        (feitos if json_existente(nome, s) and not args.refazer else pendentes).append((c, b, s, nome))

    print(f"Execuções pedidas: {len(plano)} | já concluídas: {len(feitos)} | a rodar: {len(pendentes)}")
    if args.listar:
        for c, b, s, nome in pendentes:
            print(f"  cenário {c}  seed {s}  {b}")
        return
    if not pendentes:
        print("Nada a fazer.")
        return

    commit = conferir_tag(args.sem_tag or args.teste)
    os.makedirs(SAIDA, exist_ok=True)
    arq_resumo = os.path.join(SAIDA, "resumo.txt")
    with open(arq_resumo, "a", encoding="utf-8") as f:
        f.write(f"\n=== {datetime.now():%d/%m/%Y %H:%M:%S} | commit {commit} | "
                f"{'ENSAIO (--teste)' if args.teste else 'execuções de teste'} | {len(pendentes)} a rodar ===\n")

    falhas = 0
    for i, (c, b, s, nome) in enumerate(pendentes, 1):
        perfil = os.path.join(PASTA, "perfis", f"{M.CENARIOS[c]}.json")
        cfg = config_para(b, args.teste)
        log = os.path.join(SAIDA, f"{nome}_seed{s}.txt")
        print(f"[{i}/{len(pendentes)}] cenário {c}  seed {s}  {b} ...", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as saida:
            r = subprocess.run([sys.executable, SCRIPT, "--config", cfg, "--perfil", perfil, "--seed", str(s)],
                               cwd=PASTA, stdout=saida, stderr=subprocess.STDOUT)
        dur = time.time() - t0
        dur_txt = f"{int(dur // 3600)}h{int(dur % 3600 // 60):02d}min"
        jsons = json_existente(nome, s)
        if r.returncode == 0 and jsons:
            linha = f"{nome}_seed{s} | OK | {dur_txt} | {resumo_do_json(jsons[-1])}"
        else:
            falhas += 1
            linha = f"{nome}_seed{s} | FALHOU (código {r.returncode}) | {dur_txt} | ver {log}"
        print("   " + linha, flush=True)
        with open(arq_resumo, "a", encoding="utf-8") as f:
            f.write(linha + "\n")

    print(f"\nConcluído: {len(pendentes) - falhas} OK, {falhas} com falha. Resumo em {arq_resumo}")
    if falhas:
        print("Execuções com falha são repetidas com a mesma seed (plano, Seção 7.8): rode o mesmo comando de novo.")


if __name__ == "__main__":
    main()
