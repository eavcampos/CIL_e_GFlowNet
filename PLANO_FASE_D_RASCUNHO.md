# Plano de análise da Fase D — Teste do mecanismo do vazamento em um protocolo nunca visto

**Situação:** RASCUNHO 0.1, 07/12/2026, para discussão entre Edilene e Takashi. **Ainda não vale como plano.** Ele passa a valer quando for aprovado, versionado no repositório e marcado com uma tag (Seção 7), sempre **antes** de qualquer execução da Fase D. Depois disso, o texto não se altera; mudanças entram como adendos datados, como no plano original (`PLANO_DE_ANALISE.md`, Seção 10).
**Autores:** Edilene Aparecida Veneruchi de Campos, Edson Takashi Matsubara (FACOM-UFMS).
**Relação com o plano original:** este documento não altera nada do plano de 24/11/2026 nem das execuções da Fase C. Ele reaproveita as definições (Seção 0.1 e Seção 7.2 do plano original), os testes estatísticos (Seções 7.3 a 7.8) e os hiperparâmetros congelados (Seção 5).

---

## 1. Por que esta fase existe

O artigo (versão 6.2) explica por que adapters por tarefa vazam com cinco proposições derivadas do objetivo de treino. As consequências dessas proposições se confirmaram nos oito cenários da Fase C. Mas as proposições foram escritas **depois** de conhecidos os resultados da Fase C. O mesmo vale para três análises exploratórias:
- a padronização da cabeça de Mahalanobis com poucas imagens por classe;
- a inflação medida nas imagens de teste;
- a reivindicação crescente dos adaptadores novos sobre as imagens antigas.

Um revisor pode, com razão, dizer que uma explicação ajustada a dados já vistos sempre se encaixa neles. A Fase D responde a isso: **as consequências das proposições são escritas aqui como previsões, com regras de decisão, antes de rodar um protocolo que ninguém viu**. Se elas se confirmarem, o artigo pode dizer "previsto e confirmado em protocolo independente"; se falharem, o artigo relata a falha.

## 2. O que é novo no protocolo

Três exigências: (i) conjuntos de dados ou backbone nunca usados no projeto; (ii) sementes nunca usadas; (iii) código idêntico ao da Fase C.

### 2.1 Cenários (proposta; decidir na conversa)

| # | Conjunto de dados | Protocolo | Tarefas | Backbone | O que testa a mais |
|---|---|---|---|---|---|
| D1 | CUB-200-2011 | B0 Inc20 | 10 | ViT-B/16 (ImageNet-21k), o da Fase C | Poucas imagens por classe (cerca de 30 no treino): testa a previsão sobre a padronização da cabeça de Mahalanobis (P-D8) |
| D2 | ObjectNet | B0 Inc20 | 10 | ViT-B/16 (ImageNet-21k) | Conjunto de dados novo com muitas classes e mudança de domínio |
| D3 | ImageNet-R | B0 Inc20 | 10 | **Outro backbone** (por exemplo, ViT-B/16 pré-treinada só no ImageNet-1k, ou DINOv2 ViT-B/14) | O mecanismo não depende das features da ViT-B/16 do ImageNet-21k |

CUB-200 e ObjectNet estão no LAMDA-PILOT, com divisões e ordens de classes publicadas, como os cenários 4 a 8 da Fase C. O cenário D3 reaproveita um conjunto de dados já usado, mas com um backbone novo, de modo que nenhuma execução da Fase C serve de referência para ele.

**Alternativas, se o custo pesar:** só D1 e D2 (mesmo backbone, conjuntos de dados novos); ou só D3 e uma versão de D1.

### 2.2 Sementes

2003, 2004, 2005, 2006, 2007 e 2008. Nenhuma delas foi usada em nenhuma fase do projeto.

### 2.3 Braços

- **ncm** (controle sem treino), **baseline** e **gauss**, com os mesmos hiperparâmetros da Fase C (Seção 5 do plano original).
- **fecam** (opcional): só para comparar com a cabeça de Mahalanobis; não entra em nenhuma previsão.

Total: 3 cenários × 3 braços × 6 sementes = 54 execuções (72 com o fecam). A cabeça de Mahalanobis já é gravada em toda execução com adaptadores por tarefa.

### 2.4 Verificação de protocolo, antes de qualquer previsão

Como na Seção 8.1 do plano original: com a semente da ordem de classes publicada, o NCM deve reproduzir a acurácia final publicada do SimpleCIL em D1 e D2. Essa verificação usa só o braço ncm e não olha nenhuma medida das previsões. Se ela falhar, o problema é corrigido (carregamento, divisão, transformação das imagens) e registrado em adendo, antes das execuções de teste.

## 3. Previsões

Cada previsão vem de uma proposição do artigo, que é citada. Todas são avaliadas **em cada cenário**, com as seis sementes.

**Definições usadas abaixo:**
- *vazamento para a frente F* e *para trás B*: entrada média, por par de tarefas, acima e abaixo da diagonal da matriz de vazamento;
- *nota vencedora* da tarefa k: maior nota de cosseno entre as classes da tarefa k;
- *reivindicação* do adaptador k sobre as imagens antigas: média da nota vencedora da tarefa k nas imagens de teste de todas as tarefas anteriores a k;
- *correlação com o índice da tarefa*: correlação de Spearman, dentro de uma execução, entre k e a grandeza medida em cada tarefa.

**Regra do sinal**, usada nas previsões sobre tendências: uma tendência é **confirmada no cenário** se a correlação for positiva em pelo menos 5 das 6 sementes. Com 6 sementes, a chance de 5 ou mais positivas por acaso, quando não há tendência, é 7/64 ≈ 11%. Por isso, a regra exige também que a previsão valha em **todos** os cenários para ser confirmada globalmente. Se as tendências fossem acaso, a chance de passarem nos três cenários seria cerca de 0,1%.

### P-D1 — Direção do vazamento (Corolário 1)

Com notas brutas, a linha de base tem vazamento para a frente **maior** e vazamento para trás **menor** que o NCM.
- **Teste:** duas diferenças pareadas por cenário (F da linha de base menos F do NCM; B do NCM menos B da linha de base), teste t pareado unilateral, Holm sobre os 6 testes (3 cenários × 2 direções).
- **Confirmada no cenário** se as duas forem positivas e significativas. **Refutada** se alguma média for ≤ 0.

### P-D2 — Inflação nas imagens de treino (Proposição 3)

A nota vencedora de cada tarefa, medida nas suas imagens de treino, cresce com o índice da tarefa para a linha de base e para o gauss.
- **Teste:** regra do sinal, separadamente para cada braço treinado.
- **Controle (relatado, sem regra):** para o NCM, espera-se correlação média entre −0,3 e 0,3.

### P-D3 — Inflação nas imagens de teste (Proposição 3, análise de 06/12/2026)

A mesma coisa, com a nota vencedora medida nas imagens de **teste** de cada tarefa.
- **Teste e controle:** como em P-D2.

### P-D4 — Reivindicação crescente sobre as imagens antigas (Proposição 2)

A reivindicação do adaptador k sobre as imagens de teste das tarefas anteriores cresce com k, para a linha de base e para o gauss.
- **Teste:** regra do sinal.
- **Controle:** para o NCM, espera-se correlação média ≤ 0,3.

### P-D5 — Acúmulo (Corolário 2)

O vazamento final de uma tarefa cresce com o número de tarefas que vieram depois dela, para a linha de base com notas brutas.
- **Teste:** regra do sinal.

### P-D6 — A padronização aumenta o vazamento para trás (Proposição 4)

Para a linha de base, B com notas padronizadas é maior que B com notas brutas (mesmo modelo).
- **Teste:** t pareado unilateral, Holm sobre os 3 cenários.

### P-D7 — A recusa é unidirecional (Proposição 5)

(a) Com notas brutas, o gauss tem vazamento para a frente **menor** que a linha de base (t pareado unilateral, Holm sobre os 3 cenários).
(b) **Condicional:** em todo cenário em que o gauss remover pelo menos metade do vazamento para a frente da linha de base (notas brutas), o gauss com notas padronizadas terá mediana do índice de direção D menor que 1 (vazamento residual para trás). Nos cenários em que a condição não for atendida, (b) não é avaliada, e isso é relatado.

### P-D8 — Padronização da cabeça de Mahalanobis com poucas imagens (Lema S1)

Avaliada com o script `diagnosticar_padronizacao.py`, sem treinar nada.
(a) No cenário com mediana abaixo de 50 imagens de treino por classe (previsto: D1), na cabeça sobre o NCM, a variação da nota vencedora no teste é **pelo menos 2 vezes** a variação no treino, em média sobre as tarefas.
(b) No mesmo cenário, para o gauss, medir a variação em imagens separadas do ajuste dá acurácia **maior** que medi-la nas imagens de ajuste (t pareado unilateral).
(c) Nos cenários com mediana acima de 100 imagens por classe, a razão de (a) fica **abaixo de 2**.

### Propriedades exatas (Proposição 1 e Eq. 3), verificadas e não testadas

Nenhuma acurácia de tarefa antiga aumenta de uma tarefa para a seguinte nos braços com componentes por tarefa congelados; 0 ≤ R ≤ Λ em toda avaliação; a acurácia com oráculo de tarefa é idêntica com notas brutas e padronizadas. **Qualquer violação é tratada como erro de código** e investigada antes de qualquer outra análise.

### Resultado global

A explicação do artigo é **confirmada em protocolo independente** se P-D1 a P-D5 forem confirmadas nos três cenários. P-D6 a P-D8 são relatadas uma a uma. Todas as previsões são relatadas com o mesmo destaque, confirmadas ou não.

## 4. O que cada desfecho significa

- **P-D1 a P-D5 confirmadas:** o mecanismo descrito no artigo não depende dos oito cenários em que foi formulado.
- **P-D1 falha com o backbone novo (D3):** a direção do vazamento depende das features; o artigo restringe a afirmação.
- **P-D3 falha, mas P-D2 vale:** a inflação seria um ajuste às imagens de treino, o que contradiz a análise de 06/12/2026; o artigo corrige.
- **P-D7(b) falha:** a explicação da virada para trás, depois da padronização, está incompleta.
- **P-D8 falha:** o lema continua correto, mas a explicação da falha no VTAB precisa ser revista.

## 5. Análise

Igual às Seções 7.3 a 7.8 do plano original: diferença média com intervalo de 95%, número de sementes com o sinal previsto, teste t pareado, correção de Holm por família. Tudo é relatado.

## 6. Hiperparâmetros

Os da Fase C, sem nenhuma mudança (Seção 5 do plano original). Para o backbone novo de D3, só mudam a dimensão das features e a transformação das imagens exigida pelo modelo pré-treinado, como na Seção 5.2 do plano original. O FeCAM usa os valores do repositório oficial para o conjunto de dados mais próximo, fixados aqui antes das execuções: **[a decidir]**.

## 7. Código e ordem dos passos

1. Discutir este rascunho e decidir os cenários (Seção 2.1) e os pontos marcados **[a decidir]**.
2. Acrescentar ao repositório:
   - os perfis dos novos cenários;
   - os três scripts de diagnóstico (`diagnosticar_padronizacao.py`, `verificar_lacuna_treino_teste.py`, `diagnosticar_banco_gaussiano.py`);
   - este plano, na versão final.
3. Verificar o carregamento dos novos conjuntos de dados só com o NCM (Seção 2.4).
4. Criar a tag `v1.1-fase-d` e enviá-la ao GitHub. Os novos cenários precisam entrar na matriz do executor (`matriz_execucoes.py`, `rodar_fase_c.py` ou um executor novo da Fase D). Isso é mudança de código, então a referência de congelamento passa a ser a nova tag. A garantia oferecida é verificável: `git diff v1.0-teste v1.1-fase-d` deve mostrar **nenhuma mudança** nos arquivos de treino e avaliação (`cil_nova_estrategia_2.py`, `pseudo_negativos_cil.py`, `cabeca_mahalanobis.py`, `bracos_sem_adapter.py`, `metricas_vazamento.py`). Só mudam a matriz de execuções, os perfis e os scripts novos de diagnóstico, que não treinam nada.
5. Rodar as 54 execuções (ou 72, com o fecam), depois os três scripts de diagnóstico, e só então abrir os resultados.

## 8. Pontos para decidir com o Takashi

1. Quais cenários (Seção 2.1), e qual backbone novo para D3.
2. Se o fecam entra (só descritivo).
3. Se a regra do sinal (5 de 6 sementes, em todos os cenários) é exigente o bastante, ou se as tendências devem ser testadas também com um teste agregado (por exemplo, a correlação média sobre as sementes, com teste de permutação).
4. Se vale incluir, também nesta fase, o diagnóstico exploratório em um método publicado (MOS ou EASE, Seção 4.5 do plano original).
