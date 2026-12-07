# Apresentação: "Zzzz… é Aedes?"

30 slides para uma apresentação de **15 minutos** (dezembro de 2026), organizada nos cinco pontos pedidos. O slide 2 mostra o roteiro.

**Versão enxuta (07/12/2026):** a pedido do professor, cada slide ficou com uma ideia e poucos números. Saíram os glossários (“o que quer dizer”), o quadro de objetivos do roteiro, o slide do VecNet (a arquitetura ficou citada no slide dos artigos), as descrições longas dos cartões e os rodapés detalhados. Os detalhes cortados continuam no caderno, nos relatórios do Git e na versão anterior (commit `7782eb0`), e servem de roteiro para a fala e para as perguntas.

## Os cinco pontos e o tempo de cada slide

**1 · O problema do *Aedes aegypti* e por que é preciso um algoritmo de classificação** (3 min 10 s)

| Slide | Título | Tempo |
|---|---|---|
| 1 | Capa | 10 s |
| 2 | Roteiro | 25 s |
| 3 | Um mosquito, três doenças | 20 s |
| 4 | Florianópolis: a dengue já mora aqui (notícias de 2025 e 2026) | 40 s |
| 5 | Como a cidade vigia o mosquito hoje (1.200 ovitrampas, leitura mensal) | 40 s |
| 6 | E se a armadilha pudesse ouvir? | 20 s |
| 7 | O tom do zumbido não basta: é preciso um classificador | 30 s |

**2 · Os trabalhos já feitos, por que falham e as bases contaminadas** (2 min 50 s)

| Slide | Título | Tempo |
|---|---|---|
| 8 | Nos artigos, mais de 90% de acerto | 30 s |
| 9 | A mesma gravação dos dois lados (vazamento entre treino e prova) | 40 s |
| 10 | Bases contaminadas: a pista errada | 40 s |
| 11 | Fora de casa, o acerto desaba | 35 s |
| 12 | Por isso, um detector próprio (a justificativa) | 25 s |

**3 · A trajetória, em ordem cronológica** (3 min 30 s)

| Slide | Título | Tempo |
|---|---|---|
| 13 | Três meses em uma linha (29/09 a 01/12) | 30 s |
| 14 | Fase 1: cinco versões, nenhuma aprovada (29/09 a 01/11) | 40 s |
| 15 | Do pote para a armadilha (as gravações no laboratório) | 20 s |
| 16 | Truque 1, 10/11: ouvir a armadilha vazia | 25 s |
| 17 | Truque 2, 10/11 e 27/11: enxames e apitos | 25 s |
| 18 | As bases de treino e de teste (gráfico de pontos animado: só treino, treino e teste, só teste) | 30 s |
| 19 | Fase 2: a escada no Arduino, de 25% a 88% (o ponto atual) | 40 s |

**4 · Os dados e os artigos que mais ajudaram e a demonstração da solução final** (2 min 50 s)

| Slide | Título | Tempo |
|---|---|---|
| 20 | Os dados que mais ajudaram | 35 s |
| 21 | Os artigos que mais ajudaram (o VecNet deu a arquitetura do estágio 1) | 35 s |
| 22 | Duas perguntas, dois especialistas | 25 s |
| 23 | Por dentro da máquina (do zumbido ao alarme em 4 passos: ouve, desenha o som, desconta o fundo, duas perguntas) | 40 s |
| 24 | Demonstração: um WAV novo | 35 s |

**5 · O resultado e a importância do Arduino para a vigilância sanitária** (2 min 20 s)

| Slide | Título | Tempo |
|---|---|---|
| 25 | No laboratório: quase 9 em cada 10 | 35 s |
| 26 | Sem mosquito, ela fica quieta? (17/11) | 25 s |
| 27 | Uma placa do tamanho de um dedo | 15 s |
| 28 | Uma armadilha que ouve, para a vigilância | 40 s |
| 29 | Referências | — |
| 30 | Conclusão | 25 s |

Total: cerca de 14 min 40 s.

## Arquivos

- `Apresentacao_Mosquito_Interpretabilidade.html`: versão animada e autocontida (2,4 MB). Abra no navegador; setas ou clique para avançar, `f` para tela cheia. Nos slides 7, 16, 22, 23 e 26 o conteúdo aparece **em passos**, um a cada clique (há um aviso "clique ▸" no canto). Os botões do slide 17 tocam sons sintéticos (um enxame e um apito).
- `Apresentacao_Mosquito_Interpretabilidade.pdf`: versão estática dos 30 slides, com tudo já revelado. Para gerá-lo de novo, abra o HTML com `?static` no fim do endereço e imprima em PDF, ou rode `chromium --headless --no-pdf-header-footer --print-to-pdf=Apresentacao_Mosquito_Interpretabilidade.pdf "Apresentacao_Mosquito_Interpretabilidade.html?static"` nesta pasta.
- `fotos/` e `videos/`: as fotos e o vídeo do laboratório. Esta versão usa as do slide 15 (`aspirador`, `aspirando`, `gelo`, `arduino_na_garrafa` e o vídeo `armadilha_arduino`) e a do slide 27 (`arduino_no_pote`). As outras fotos e os vídeos do artigo do eLife ficaram na versão de 53 slides.
- `artigos/`: a primeira página do artigo VecNet, usada no slide 21, e `artigos/primeiras_paginas/`, as miniaturas das primeiras páginas dos outros artigos citados (slides 8, 11 e 21; tabela abaixo).
- `figuras/`: a figura da demonstração (slide 24), copiada da saída do caderno (§7).

### As primeiras páginas dos artigos

Cada miniatura é a página 1 do PDF publicado pelos autores ou pela revista, renderizada com `pdftoppm`. As de artigos com licença Creative Commons têm 420 px de largura. As dos preprints que estão só com a licença padrão do arXiv (sem permissão de redistribuição) têm 300 px, tamanho em que o texto não se lê: servem para identificar o trabalho citado, como uma citação. O artigo de Joelianto et al. (2024) não tem versão aberta e ficou sem miniatura.

| Arquivo | Artigo | Fonte do PDF | Licença | Slides |
|---|---|---|---|---|
| `mukundarajan_2017.jpg` | Mukundarajan et al., *eLife* 6:e27854, 2017 | eLife | CC BY 4.0 | 21 |
| `vasconcelos_2020.jpg` | Vasconcelos, Nunes e Gomes, *Scientific Data* 7:382, 2020 | Nature | CC BY 4.0 | 21 |
| `kiskin_humbugdb_2021.jpg` | Kiskin et al., HumBugDB, NeurIPS 2021 | arXiv:2110.07607 | CC BY 4.0 | 21 |
| `mosquitosong_2024.jpg` | Supratak et al., MosquitoSong+, *PLOS ONE* 19, 2024 | PLOS ONE | CC BY 4.0 | 8 |
| `fernandes_2021.jpg` | Fernandes, Cordeiro e Recamonde-Mendoza, 2021 | arXiv:2008.09024 | licença padrão do arXiv | 8 |
| `paim_2023.jpg` | Paim et al., 2023 | arXiv:2306.10091 | licença padrão do arXiv | 8 |
| `drbiol_2025.jpg` | Hou, Liu, Shen e Roberts, DR-BioL, 2025 | arXiv:2510.00346 | licença padrão do arXiv | 8 |
| `biodcase_2026.jpg` | Hou et al., BioDCASE 2026 | arXiv:2603.20118 | licença padrão do arXiv | 11 e 21 |
| `gong_2026.jpg` | Gong et al., 2026 | arXiv:2610.09737 | licença padrão do arXiv | 11 |
| `kapoor_narayanan_2023.jpg` | Kapoor e Narayanan, *Patterns* 4(9), 2023 (versão do arXiv) | arXiv:2207.07048 | licença padrão do arXiv | 21 |
| `../vecnet_pagina1.jpg` | Campos et al., VecNet, ACM MM 2022 | arXiv:2207.13843v2 | CC BY-NC 4.0 | 21 |

As fotos foram **recortadas para não mostrar o rosto de ninguém**, porque este repositório é público; o vídeo é de 05/11/2026 e está sem som. As referências cruzadas dentro dos slides ("slides 3 a 7") são calculadas pelo título de cada slide quando a página abre, e os desenhos de cada slide ficam protegidos: se um slide sair, a navegação continua funcionando.

Versões anteriores no Git: 53 slides, com a parte técnica completa (commit `95e5193`); 20 slides (commit `802b68f`); a versão didática de 38 slides (commit `da5616f`).

## De onde vem cada número

**Os números do detector final saem do caderno** `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb`, que é a única fonte da verdade do resultado. Se os dois divergirem, vale o caderno. Os outros números têm a fonte dita no rodapé de cada slide:

- **A trajetória** (slides 9 a 11, 13 a 19 e 20) vem dos relatórios e cadernos guardados no histórico do Git: os relatórios em `reports/` até o commit `8d73f3c` (29/09 a 01/11/2026) e a versão completa do caderno (commit `592fef0`), com as §19.1 a §19.24 e todas as tentativas no Arduino. Os cadernos da fase 1 são `mosquito_wingbeat_estudo.ipynb`, `validacao_corrigida_2026_10_01.ipynb`, `confiabilidade_binaria_aedes_2026_10_01.ipynb`, `reproducao_estudos_originais_2026_10_03.ipynb` e as versões antigas do detector ternário.
- **O tom do zumbido** (slide 7) vem da §3 da versão completa do caderno (commit `924a657`).
- **As notícias** (slides 4, 5 e 28) vêm de reportagens e boletins públicos, listados no slide 29.
- **Os números dos outros trabalhos** (slides 8 a 11) são os relatados pelos autores. Os de DR-BioL e MosquitoSong+ foram reexecutados com os pesos originais em 03/10/2026 (85,26% e 92,78%), e as auditorias das partições estão em `reports/reproducao_estudos_originais_2026_10_03.md` (commit `bc14545`).

| Slide | Fonte | O que entra no slide |
|---|---|---|
| 4 | ND Mais, 11/11/2025 (dados da Secretaria Municipal de Saúde) | Florianópolis, janeiro a outubro: 11.740 casos confirmados, 283 internações e 23 mortes em 2024; 1.867, 140 e 3 em 2025 |
| 4 | ND Mais, 26/11/2026 | SC: +120% de casos prováveis nas três primeiras semanas de novembro (727 em 2026 contra 331 em 2025); a frase do secretário de Estado da Saúde sobre o El Niño |
| 5 e 28 | ND Mais, 11/11/2025 e 21/11/2025 (o segundo é conteúdo pago pela prefeitura) | 1.200 ovitrampas, uma a cada 300 m, palhetas analisadas em laboratório, monitoramento mensal |
| 8 | os trabalhos citados, o caderno *Mosquito_v2* recebido em 14/10 e a nossa cascata de outubro | as acurácias relatadas |
| 9 | relatórios de 01/10, 03/10 e 14/10/2026 | sobreposição de gravações entre treino e prova (MosquitoSong+, *Mosquito_v2*, Paim et al. e a nossa validação de 01/10) |
| 10 | relatório v1 (29/09), reanálise v2 (20/10) e análise de 01/11/2026 | atalhos de fonte, de aparelho e de taxa de amostragem; duplicatas; grupos independentes; acurácia com classe rara |
| 11 | Hou et al., arXiv:2603.20118 (Tabela V); Gong et al., arXiv:2610.09737; relatórios de 03/10, 20/10 e 01/11/2026 | o acerto "em casa" contra o acerto num lugar novo |
| 14 | relatórios de 29/09 a 01/11/2026 | as cinco versões da fase 1 |
| 16 e 17 | caderno §4 e §5 | calibração C2, enxames e apitos sintéticos |
| 18 | caderno §2.7 e §3 | base pública do estágio 2 (5.643: Funchal 1.867 *Aedes* e 1.077 outros; Torres 300 *Aedes*; Abuzz, HumBug, MosquitoSong e UFRGS 1.973 outros e 137 ruídos; ESC-50 289 ruídos), os 4 dias do Arduino (30/09: 87 *Aedes*; 21/10: 180 *Aedes* e 63 ruídos; 05/11: 259 *Aedes* e 137 ruídos; 07/11: 96 outros e 15 ruídos) e a prova limpa de 17/11 (198 da armadilha vazia e 129 da varredura); cada ponto vale 10 exemplos, arredondado |
| 19 | versão completa do caderno (commit `592fef0`), §19.13 a §19.24 | a escada: até 25% sem o Arduino no treino, 54%, 62% (calibração C2), 69% (enxames), 81% (30/09 de ouvido), 79% (apitos), 87,6% (ConvNeXt 2D e corte aninhado) |
| 20 | caderno §2.7, §2.8 e §3; versão completa §19.13, §19.23 e §19.24 | os 4 dias do Arduino (849 janelas); as 5.643 gravações públicas do estágio 2 por fonte; o que atrapalhou |
| 22 e 23 | caderno §1 a §7 | a cascata: ConvNeXt 2D (85.113 parâmetros) e CNN 1D (9.889), calibração C2 e a regra p_m > 0,5 e p_a > t_d |
| 24 | caderno §7 | `prever_wav_arduino(ARQ_VARR, ARQ_AMB17)`: armadilha vazia 0/198 e varredura 5/129 em alarme; a figura de p_m e p_a segundo a segundo |
| 25 | caderno §6 | 88% (87,6%) dos segundos de *Aedes* viram aviso, contra 1 em 215 do ruído e 1 em 96 do outro mosquito; por dia, 80%, 93% e 99% |
| 26 | caderno §6 e §7 | 17/11: armadilha vazia, 0 aviso em 198 segundos; varredura de tom puro, 5 em 129 |
| 28 | ficha técnica do Arduino Nano 33 BLE Sense; caderno §7 e §8; v1 no Git (commit `8e04b88`) | 6 redes e 285 mil parâmetros (3 × 85.113 + 3 × 9.889), cerca de 285 KB em 8 bits, contra 1 MB de memória de programa e 256 KB de RAM; o classificador INT8 de 892 bytes da v1 |

A sequência segundo a segundo do slide 26 foi recalculada a partir das notas que o caderno guarda (`cache_notebook/principal_e1_e2.json`), com a mesma regra de decisão da §6, e os totais batem com as tabelas do caderno. São ilustrações, e os slides dizem isso: as barras do slide 16, as ondas do slide 17 e os esquemas de quadradinhos do slide 9.

**Limites** (detalhados na §8 do caderno e resumidos no slide 25): todos os números do detector vêm dos mesmos 4 dias usados no desenvolvimento. A validação aninhada protege o limite do aviso de cada dia (`t_d`), mas não a escolha da arquitetura, da grade de limites nem do teto de 2%. Toda a classe "outro mosquito" do Arduino vem de uma única gravação (07/11), e o limite para uso em campo é baixo (`p_a > 0,05`). Hoje a placa grava e o computador decide; rodar as redes na própria placa ainda não foi testado. Falta um teste às cegas num dia novo, de preferência com outra espécie na mesma armadilha.
