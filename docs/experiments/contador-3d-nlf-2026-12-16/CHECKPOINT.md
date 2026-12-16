# Checkpoint de retomada do contador NLF 3D

**Experimento pausado em 16 de dezembro de 2026.** A otimização de CPU está aplicada nesta branch. O contador automático mantém a regra original de troca de lado. Sete alternativas vivem fora do pacote instalado. A última decisão foi arquivar o trabalho para revisão futura. Nenhuma alternativa foi aprovada para uso como padrão.

## Como voltar a este ponto

1. Localize a branch `codex/contador-3d-nlf-20261216` de `flexible-rep-counter`. Preserve o histórico completo até o commit base.
2. Leia o [relatório e guia offline](README.md). Comece por uma execução rápida de [reproduzir.py](reproduzir.py) na raiz da biblioteca.
3. Confira a correspondência dos oito arquivos. O executor reconstrói o estado arquivado em uma pasta temporária. Se aparecer `False`, compare o checkout atual com o [manifesto](manifesto.json) antes de atribuir resultados ao código novo.
4. Avalie a mudança de CPU separadamente. Se retomar a precisão, comece pelo teste de troca tardia, pelos casos de perda de sinal e pela identificação do lado que originou a foto. Os controles sintéticos podem rodar sem qualquer serviço externo.

| Marco | Revisão da biblioteca | Escopo |
| --- | --- | --- |
| Base de comparação | `5d5bafce2e951233848d1b7ddbb14661fbeee5c9` | Configurações originais de 2D e 3D |
| CPU | `94eb3d611050b218a8a3eda2dabe7768c98e94a0` | Três fontes, benchmark e dez testes |
| Precisão | `6a0c7be398d041738c535fe52eae3984d9abb906` | Duas ferramentas experimentais e dezoito testes |
| Arquivo | A versão desta pasta na branch acima | Checkpoint, guia, patches, manifesto e tabelas |

A base de comparação já inclui a janela de 1.000 ms para `combine="all"` no modo fixo. A biblioteca de referência observada em serviço era `e20f6c0` e usava 4.000 ms nesse modo. O fluxo observado omitia o identificador de exercício e entrava no modo automático. A janela de coincidência do modo fixo não explica a sobrecontagem observada.

## Decisões técnicas preservadas

- Trabalhar primeiro na cópia local e conferir os bytes antes de testar uma cópia isolada. Conferir novamente o caminho, a revisão e as configurações antes de comparar medições.
- Manter o algoritmo genérico por modalidade. A seleção, a ordem das consultas ao cache de variâncias, a recalibração, os identificadores dos extremos e as fotos fazem parte do comportamento a preservar.
- Os dois patches do [guia](README.md) são independentes sobre a base original. A branch já contém ambos. Os hashes permitem identificar as versões finais mesmo se houver cópias de trabalho mais antigas.
- A alteração de CPU teve paridade nos dados testados. O cache retém uma cópia dos extremos. Medir novamente tempo e memória com históricos mais longos ao portar a mudança.
- Os testes de precisão avaliam opções explícitas. Não há configuração de implantação que habilite os experimentos. A política padrão é a de [angle_session.py](../../../src/flexible_rep_counter/angle_session.py).
- Não houve atualização do serviço, da imagem, do lock implantado, das rotas ou da infraestrutura. Os nove processos de teste isolados terminaram com remoção confirmada. A máquina de teste foi observada desligada no encerramento. A retomada offline dispensa máquina remota.

## Histórico técnico

| Etapa | Evidência e consequência |
| --- | --- |
| Linha de base | Preservados os testes de ordem de seleção com e sem reutilização de objetos. A proposta antiga que divergia em 2D ficou de fora. |
| CPU | Mesmas saídas nos 66.288 passos históricos 2D e 9.221 passos reconstruídos em 3D. Dez pares alternados por ambiente. As âncoras não apresentaram economia consistente. |
| Origem da sobrecontagem | O mesmo estímulo de controle passou de 14 para 19 com a liberação inicial em `6fec9b0`, e para 27 com as trocas em `4eb20eb`. A prioridade ao sincronismo em `36111f6` bloqueou trocas sem consumir o crédito do outro lado. |
| Seleção | No par `bf7e6ad` e `da9d8e7`, mantendo os parâmetros, a seleção passou do passo 240 ao 51 e o total interno de 18 para 37. A antecipação expôs uma política de crédito já existente. Os totais são observações, sem valor de gabarito. |
| Primeiros controles | Desativar trocas perde movimentos alternados. Consumir todo o bruto ao reconhecer sincronismo reproduziu os totais exploratórios de 31 e 21, mas também pode descartar trabalho unilateral válido. |
| Pareamento | Uma liberação em lote pode conter vários ciclos. Registrar os extremos por ordinal antes da abertura do limiar de amplitude. Créditos descontínuos podem fazer o consumidor escolher a foto do ciclo errado. |
| Observação recente | Limitar o crédito a uma sequência contígua e recente. Tratar perda completa como interrupção da observação. Pulsos separados por repouso longo não bastam para autorizar uma troca. |
| Última revisão | `evidence` apresentou o menor erro médio nos 160 sinais adicionais. Piorou em 22 sequências e concentra grande parte do ganho em condições cuja representação no produtor é limitada. Permanece experimental. |

## Perguntas para a próxima avaliação

1. O ganho se mantém em **outros vídeos**, com ciclos e lados anotados independentemente? Separar vídeos de ajuste e de avaliação. As duas capturas usadas aqui provêm de um único clipe.
2. O produtor distingue articulação imóvel, estimada e ausente? Um ponto projetado fora da imagem pode continuar marcado como observado. Um corte geométrico isolado também muda a seleção.
3. A exibição ocorre no momento esperado quando a série começa em fases diferentes do movimento? Medir latência por ciclo, saltos e tempo até a primeira repetição, além do total.
4. O lado e os dois extremos de cada foto continuam certos durante alternâncias rápidas, pausas, oclusões e trocas sucessivas? Verificar o pedido e a entrega separadamente.
5. Ao revisar a CPU em uma base mais nova, continuam iguais as regras temporais, os dois modos fixos, as âncoras, o fallback Y e a ordem de seleção em 2D?

## Limites do arquivo

Este checkpoint portátil preserva decisões, revisões, resultados e instruções de reprodução. As tabelas públicas contêm sinais sintéticos ou agregados de avaliação. O diário operacional, os registros individuais, os vídeos e o relatório interativo por quadro ficam fora do Git. O pacote reproduz a validação sintética e o benchmark da biblioteca. Os resultados de captura e integração são evidências históricas e exigem dados autorizados para uma nova execução.
