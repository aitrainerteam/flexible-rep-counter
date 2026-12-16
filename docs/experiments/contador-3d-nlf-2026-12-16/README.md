# Contador NLF 3D · CPU e trocas de lado

**Arquivo experimental de 16/12/2026.** A otimização de CPU preservou as saídas testadas. As mudanças de contagem exigem mais avaliação. Consulte o [checkpoint](CHECKPOINT.md) para retomar a investigação, localizar as revisões e decidir o próximo teste.

## Reproduzir em um checkout limpo

Use um clone Git completo com a base `5d5bafce2e951233848d1b7ddbb14661fbeee5c9` acessível localmente. O arquivo de código-fonte baixado sem o histórico Git não contém os objetos necessários. A referência local usa Python 3.13.1, NumPy 2.5.3, pytest 9.1.1 e python-dotenv 1.2.2. O [pyproject.toml](../../../pyproject.toml) descreve as dependências de desenvolvimento. O executor não instala nada.

Com essas dependências disponíveis, execute **na raiz do repositório** uma das opções abaixo.

```sh
python -I -B docs/experiments/contador-3d-nlf-2026-12-16/reproduzir.py
```

```sh
python -I -B docs/experiments/contador-3d-nlf-2026-12-16/reproduzir.py --completo
```

| Controle | Rápido | Completo |
| --- | ---: | ---: |
| Arquivos da mudança reconstruídos | 8 | 8 |
| Testes novos | 28 | 28 |
| Simulações fixas com hashes de referência | 40 | 448 |
| Simulações adicionais com ruído | 0 | 1.280 |
| Pares de CPU / memória | 2 / 1 | 10 / 3 |

O [executor](reproduzir.py) lê os objetos locais com Git, verifica os hashes do [manifesto](manifesto.json), aplica os dois patches em diretório temporário e compara os oito arquivos resultantes. Procure `Correspondência com o checkout fornecido: True` para confirmar que a árvore em disco é a versão medida. Se o checkout já evoluiu, o executor ainda testa a reconstrução arquivada. Os testes usam um bloqueio de rede no processo Python e não acessam vídeo, serviço de inferência ou credenciais.

A execução completa usa 28 cenários × 8 políticas × 2 taxas, além de 8 sementes × 10 trajetórias × 2 taxas × 8 políticas. Os hashes correspondem ao ambiente de referência. Se outra plataforma divergir, examine contagens, seleção, extremos e diferenças numéricas antes de atualizar qualquer referência.

## Revisar uma mudança sem a outra

| Mudança | Arquivos e evidência |
| --- | --- |
| [01-cpu.patch](review/01-cpu.patch) | [Detector e matemática](../../../src/flexible_rep_counter/core/math_engine.py), [variâncias](../../../src/flexible_rep_counter/core/variance_angle_selector.py), [sessão 2D](../../../src/flexible_rep_counter/session.py), [testes de paridade](../../../tests/test_counter_cpu_parity.py) e [benchmark](../../../benchmarks/compare_counter_cpu.py) |
| [02-precision-final.patch](review/02-precision-final.patch) | [Políticas opcionais](../../../experiments/mirror_policies.py), [cenários](../../../experiments/mirror_scenarios.py) e [testes de precisão](../../../tests/test_mirror_experiments.py) |

Cada patch pode ser aplicado sobre a base original. Nesta branch ambos já estão aplicados. Para examinar as diferenças sem alterar sua árvore, use os comandos abaixo. O segundo compara exclusivamente a etapa de precisão.

```sh
git diff 5d5bafc 94eb3d6
git diff 94eb3d6 6a0c7be
```

O [benchmark](../../../benchmarks/compare_counter_cpu.py) também aceita `--before` com o caminho de uma árvore original que tenha as mesmas configurações. O executor acima prepara essa árvore automaticamente.

## CPU por quadro

O detector calcula os dois percentis em uma chamada e reutiliza a calibração enquanto os extremos conservam seus valores. Alterações no lugar invalidam o cache, inclusive quando o tamanho da lista permanece igual. O caminho rápido de leitura da calibração só vale para a classe exata do detector. A seleção preserva a assinatura do cache, a ordem das consultas e os IDs dos extremos.

Tempos em milissegundos por chamada da biblioteca, com as entradas preparadas antes da medição. Cada par compara dois processos novos em ordem alternada. O ganho é a mediana de `100 × (1 − depois/antes)` por par. O intervalo interquartil (IIQ) está em pontos percentuais.

| Modo | Mac antes → depois | Ganho · IIQ | VM isolada antes → depois | Ganho · IIQ |
| --- | ---: | ---: | ---: | ---: |
| 2D ângulo | 0,7893 → 0,5592 | 29,09% · 0,51 | 3,4198 → 2,1175 | 37,81% · 0,80 |
| 2D Y | 2,1975 → 1,8749 | 13,99% · 1,51 | 7,5969 → 5,9751 | 21,45% · 1,32 |
| 2D com perda | 0,6826 → 0,4881 | 28,18% · 0,82 | 2,9632 → 1,8343 | 37,65% · 1,93 |
| 3D automático | 0,2912 → 0,1772 | 38,99% · 0,82 | 1,3534 → 0,7305 | 46,25% · 1,84 |
| 3D fixo any | 0,0981 → 0,0478 | 51,18% · 1,54 | 0,4665 → 0,2045 | 56,05% · 1,16 |
| 3D fixo all | 0,0987 → 0,0481 | 50,96% · 0,71 | 0,4645 → 0,2058 | 55,85% · 0,67 |
| Âncoras | 0,0059 → 0,0059 | 0,62% · 5,51 | 0,0246 → 0,0245 | 0,13% · 2,70 |

- Nos seis primeiros modos houve ganho em todos os dez pares de cada ambiente. Âncoras ganharam em 6/10 e 5/10, sem evidência de melhora consistente. A medição histórica de âncoras inclui a montagem das duas juntas. O benchmark portátil mede somente a chamada.
- Pico mediano de memória residente do processo com os sete modos, em três pares separados, de 62,17 para 62,08 MiB no Mac e 42,00 para 43,69 MiB na VM. Pico de alocações Python no automático de 141,71 para 147,58 KiB e 161,38 para 162,01 KiB. A cópia dos extremos cresce com o histórico.
- Mac arm64 e Linux x86_64 isolado, este com Python 3.10.12 e NumPy 1.26.4. Os 448 casos fixos tiveram resultados discretos iguais. Em outra comparação de sete modos, 489 dos 2.016 passos diferiram entre ambientes apenas em ponto flutuante, até 4,55 × 10⁻¹³. Dentro de cada ambiente, o patch preservou os resultados.
- Nos replays locais com 9.221 passos reconstruídos, o modo automático passou de 0,3009 para 0,1568 ms por quadro, economia pareada de 48,04% e IIQ de 0,30 pp. Esses tempos não permitem estimar a economia da GPU ou a latência do treino inteiro.

## Por que a contagem saltou

Na [sessão automática](../../../src/flexible_rep_counter/angle_session.py), os dois detectores continuam contando. A seleção inicial pode esconder um ciclo até a próxima confirmação. Isso explica **0 → 2**. Quando a janela de troca classificou o lado atual como parado, a estreia do outro lado acrescentou quatro ciclos e levou **3 → 7**.

O classificador encerrou 14 janelas por sincronismo sem consumir o crédito antigo do lado de retorno. Na janela final, só um ciclo de cada lado nos últimos quatro segundos ficou abaixo do mínimo de dois por lado. Mesmo com escore de sincronismo de 0,965, houve troca. O bruto do lado que entrou era 18 e o crédito registrado ainda era 3. O cálculo foi **22 + (18 − 3) = 37**. O deslocamento passou de 3 a 19 e o piso exibido de 22 a 37. O piso impede recuos, mas não identifica ciclos já pagos pelo outro lado.

O primeiro salto exige investigar a liberação inicial. Os outros dois envolvem o crédito acumulado. Substituir lacunas por uma pose constante, como controle artificial, adiantou a decisão de troca e manteve os saltos.

## Comparar políticas

| Opção | Hipótese avaliada |
| --- | --- |
| `default` | Contagem original da biblioteca |
| `fixed_side` | Permanecer na primeira articulação selecionada |
| `sync` | Consumir o bruto do parceiro quando a decisão reconhece sincronismo |
| `paired` | Descontar apenas ciclos pareados na mesma direção, com tolerância inicial de 250 ms |
| `visible` | Exigir observação contínua antes da troca |
| `paired_visible` | Combinar pareamento e evidência de observação |
| `recent` | Pagar apenas a sequência contígua recente e descartar crédito antigo |
| `evidence` | Acrescentar movimento unilateral observado e acompanhamento do parceiro visível sem crédito retroativo |

Para inspecionar um caso particular na raiz da biblioteca, com as dependências disponíveis, use por exemplo

```sh
FLEXIBLE_REP_COUNTER_3D_CONFIG="$PWD/configs/nlf_3d.toml" PYTHONPATH="$PWD/src" python -B -m experiments.mirror_scenarios --fps 15 --case late_stop --policies default recent evidence
```

### Capturas com referências independentes do contador

A e B tiveram janelas diferentes sobre **o mesmo clipe**. O gabarito disponível tinha 85 ciclos confirmados, 12 inconclusivos e dois excluídos. A avaliação abaixo considera apenas séries completas aceitas e referências inteiras dentro de cada janela. Uma série com falha de ativação e duas parciais ficaram de fora. Um salto contribui com uma unidade por incremento exibido. Cada referência pode receber no máximo uma unidade, com pareamento ordenado e preferência pelos eventos próximos ao retorno.

| Captura e política | Referências | TP / FP / FN | Precisão | Recall | F1 | Maior salto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · padrão | 43 | 40 / 27 / 3 | 59,7% | 93,0% | 0,727 | 15 |
| A · recent ou evidence | 43 | 40 / 8 / 3 | 83,3% | 93,0% | 0,879 | 2 |
| B · padrão | 63 | 60 / 41 / 3 | 59,4% | 95,2% | 0,732 | 19 |
| B · recent ou evidence | 63 | 60 / 11 / 3 | 84,5% | 95,2% | 0,896 | 2 |

Os FP incluem incrementos sem correspondência em trechos inconclusivos. Excluindo só esses incrementos, F1 passa de 0,800 a 0,941 em A e de 0,764 a 0,945 em B. Nenhum desses cálculos estabelece o total físico definitivo.

As medianas até a primeira repetição foram mantidas em 3,80 s e 3,60 s. Nas três séries comuns, 16 de 39 ciclos pareados diferiram mais de 500 ms entre capturas. Recomeçando cada detector no mesmo quadro, 40 de 40 ficaram dentro de 500 ms. A variação do instante de início merece avaliação independente dos saltos.

### Robustez e compatibilidade

Em 160 sequências adicionais por política, com ruído, perda e cadências irregulares, o erro absoluto médio do total foi de 3,34 no padrão, 3,36 em `recent` e 1,86 em `evidence`. Esta última melhorou 48 casos, empatou 90 e piorou 22. Os dados impõem quatro limites à adoção.

1. **Visibilidade.** Lado ausente e predição espúria respondem por 194 de 236 erros absolutos evitados. Sem esses grupos o erro médio caiu de 2,10 a 1,77. O produtor observado não emitia `predicted` e podia marcar pontos fora do quadro como `observed`. A projeção incompleta não prova oclusão física.
2. **Alternância e tempo.** Nas trocas repetidas o erro absoluto acumulado subiu de 62 para 76. Em alternâncias, F1 com janela de ±500 ms do retorno caiu de 0,437 para 0,367. O caso de oclusão temporária apresentou totais de 13 e 15 ao inverter os lados.
3. **Fotos.** O consumidor simulado reproduziu exatamente 138 de 144 referências de pares solicitados. Ajustar a precisão numérica recuperou cinco diferenças e reincluir uma amostra ausente recuperou a sexta. O crédito descontínuo pode deslocar o ordinal da foto. Pedido, disponibilidade e entrega são etapas distintas.
4. **Custo.** Em uma amostra separada, `evidence` custou cerca de 5% a mais de CPU do que o automático já otimizado. A sessão real exercitou o código anterior. Os candidatos foram executados isoladamente.

### Evidências e cobertura

| Arquivo | Conteúdo |
| --- | --- |
| [CPU](tabelas/cpu.csv) | 28 linhas com duas bases, dois ambientes e sete modos. O quadro principal usa `5d5bafc` |
| [Simulações](tabelas/simulacoes.csv) | 1.344 combinações a 6, 10, 15 e 30 FPS, incluindo orientação invertida a 15 e 30 FPS |
| [Assimetria](tabelas/assimetria.csv) | 20 diferenças de total ao inverter os lados em 448 comparações |
| [Robustez](tabelas/robustez.csv) | 264 agregados das [trajetórias com ruído](lab/cold_trials.py). A taxa zero agrega as duas frequências |
| [Totais](tabelas/totais.csv) | 16 agregados de capturas, uma linha por política e captura. Os tempos de retorno negativos indicam exibição antes do retorno anotado |

Na biblioteca, 206 testes passaram na avaliação completa e o teste preexistente de fallback Y continuou falhando. Três testes retornaram cedo por ausência de fixtures NDJSON. Os 28 testes adicionais passaram. Os controles anteriores de integração já apresentavam divergências de serialização de `image_size`, ordem de encerramento de um worker e 18 de 26 totais de regras explícitas no cliente JavaScript. Esses itens permanecem fora da correção de CPU.

O pacote portátil inclui a parte reproduzível a partir desta biblioteca. As medições históricas de integração e capturas aparecem apenas como sínteses. Os dados de origem e o relatório por quadro não são necessários para executar as simulações.
