# Apresentação: "Zzzz… é Aedes?"

26 slides para uma apresentação de **15 minutos** (dezembro de 2026), preparada para defesa de proposta de TCC (IFSC · Pós-graduação em Computação Científica voltada à Indústria) e organizada nos cinco pontos pedidos. O slide 2 mostra o roteiro.

**Versão enxuta de pós-graduação / proposta de TCC (07/12/2026):** consolidada de 31 para **26 slides** de leitura rápida (~12 min 50 s, com ~2 min de folga para a banca de 15 min). Mantém a limpeza visual (uma ideia por slide e poucos números), etiquetas técnicas (`.tec`) com os conceitos formais e hiperparâmetros exatos de treinamento do caderno (`§4`–`§6`), o protocolo de validação **LODO** no slide 15, o mapa de calor da **matriz de confusão 3×3 (VP / FN / FP / VN)** no slide 20 e o **slide 24 (O plano do TCC)** — tudo com animações vetoriais que degradam de forma estática no PDF via `?static`.

## Os cinco pontos e o tempo de cada slide

**1 · O problema do *Aedes aegypti* e por que é preciso um algoritmo de classificação** (2 min 55 s)

| Slide | Título | Tempo |
|---|---|---|
| 1 | Capa | 10 s |
| 2 | Roteiro e objetivos | 20 s |
| 3 | Um mosquito, três doenças | 20 s |
| 4 | Florianópolis: a dengue já mora aqui (notícias de 2025 e 2026) | 35 s |
| 5 | Como a cidade vigia o mosquito hoje (1.200 ovitrampas, leitura mensal) | 35 s |
| 6 | E se a armadilha pudesse ouvir? | 25 s |
| 7 | O tom do zumbido não basta: é preciso um classificador | 30 s |

**2 · Os trabalhos já feitos e por que um detector próprio** (2 min 00 s)

| Slide | Título | Tempo |
|---|---|---|
| 8 | Nos artigos, mais de 90% de acerto (5 artigos publicados/preprints, cada um na sua tarefa) | 30 s |
| 9 | A mesma gravação dos dois lados (vazamento entre treino e prova + regra de Kapoor & Narayanan) | 35 s |
| 10 | Fora de casa, o acerto desaba (BioDCASE 2026 baseline/melhor equipe + MosquitoSong+ em áudio mono) | 35 s |
| 11 | Por isso, um detector próprio (3 regras rápidas contra vazamento, queda fora de casa e otimismo) | 20 s |

**3 · A trajetória, em ordem cronológica** (2 min 30 s)

| Slide | Título | Tempo |
|---|---|---|
| 12 | Três meses em uma linha (29/09 a 01/12: Fase 1 com 5 versões reprovadas, Fase 2 no Arduino com C2 + enxames/apitos, Fase 3 caderno + Zenodo) | 35 s |
| 13 | Do pote para a armadilha (as gravações no laboratório) | 20 s |
| 14 | Truque 1: ouvir a armadilha vazia (calibração C2 pelo ruído da armadilha) | 25 s |
| 15 | Como validamos no Arduino (LODO em 4 rodadas + corte aninhado `t_d` + prova limpa 17/11) | 35 s |
| 16 | Fase 2: a escada no Arduino, de 25% a 88% (o ponto atual) | 35 s |

**4 · A solução final: dados, artigos e o detector em 4 passos** (1 min 45 s)

| Slide | Título | Tempo |
|---|---|---|
| 17 | Os dados que mais ajudaram (o próprio Arduino + Funchal como base âncora + pesos inversos por fonte) | 30 s |
| 18 | Os artigos que mais ajudaram (o VecNet deu a arquitetura do estágio 1) | 30 s |
| 19 | Por dentro da máquina (4 passos animados + decisão em 2 fases ConvNeXt 2D → CNN 1D + hiperparâmetros de treino do caderno §4–§5) | 45 s |

**5 · O resultado, o Arduino para a vigilância e o plano do TCC** (3 min 40 s)

| Slide | Título | Tempo |
|---|---|---|
| 20 | No laboratório: quase 9 em cada 10 (matriz de confusão 3×3 VP/FN/FP/VN + dia a dia + ressalvas; AUROC 0,97, acc. bal. 0,870) | 45 s |
| 21 | Sem mosquito, ela fica quieta? (prova limpa de 17/11: 0/198 vazia e 5/129 varredura de apito) | 30 s |
| 22 | Uma placa do tamanho de um dedo | 20 s |
| 23 | Uma armadilha que ouve, para a vigilância (ovitrampa × armadilha + barras de Flash 1 MB e SRAM 256 KB) | 40 s |
| 24 | O plano do TCC (teste cego e novas espécies → TinyML INT8 → validação em campo) | 50 s |
| 25 | Referências | — |
| 26 | Conclusão | 35 s |

Total: cerca de **12 min 50 s** (deixando ~2 min de margem para uma defesa de 15 minutos).

## Arquivos

- `Apresentacao_Mosquito_Interpretabilidade.html`: versão animada e autocontida (~2,1 MB). Abra no navegador; setas ou clique para avançar, `f` para tela cheia. Nos slides 7, 14, 19 e 21 o conteúdo aparece **em passos**, um a cada clique (há um aviso "clique ▸" no canto). Os slides 10, 12, 15, 16, 17, 19, 20, 23 e 24 incluem gráficos vetoriais e indicadores animados (barras `.growx`/`.growy`, contadores `.count`, células `.dot`, partículas `.mov`, equalizador `.eq` e pulso `.pulse`).
- `Apresentacao_Mosquito_Interpretabilidade.pdf`: versão estática dos 26 slides, com tudo já revelado. Para gerá-lo de novo, abra o HTML com `?static` no fim do endereço e imprima em PDF, ou rode `chromium-browser --headless --no-pdf-header-footer --print-to-pdf=Apresentacao_Mosquito_Interpretabilidade.pdf "Apresentacao_Mosquito_Interpretabilidade.html?static"` nesta pasta.
- `fotos/` e `videos/`: as fotos e o vídeo do laboratório. Esta versão usa as do slide 13 (`aspirador`, `aspirando`, `gelo`, `arduino_na_garrafa` e o vídeo `armadilha_arduino`) e a do slide 22 (`arduino_no_pote`). As outras fotos e os vídeos do artigo do eLife ficaram na versão de 53 slides.
- `artigos/`: a primeira página do artigo VecNet, usada no slide 18, e `artigos/primeiras_paginas/`, as miniaturas das primeiras páginas dos outros artigos citados (slides 8, 10 e 18; tabela abaixo).
- `figuras/`: figura auxiliar da saída do caderno (§7), mantida no repositório como material de apoio.

### As primeiras páginas dos artigos

Cada miniatura é a página 1 do PDF publicado pelos autores ou pela revista, renderizada com `pdftoppm`. As de artigos com licença Creative Commons têm 420 px de largura. As dos preprints que estão só com a licença padrão do arXiv (sem permissão de redistribuição) têm 300 px, tamanho em que o texto não se lê: servem para identificar o trabalho citado, como uma citação. O artigo de Joelianto et al. (2024) não tem versão aberta e ficou sem miniatura.

| Arquivo | Artigo | Fonte do PDF | Licença | Slides |
|---|---|---|---|---|
| `mukundarajan_2017.jpg` | Mukundarajan et al., *eLife* 6:e27854, 2017 | eLife | CC BY 4.0 | 18 |
| `vasconcelos_2020.jpg` | Vasconcelos, Nunes e Gomes, *Scientific Data* 7:382, 2020 | Nature | CC BY 4.0 | 18 |
| `kiskin_humbugdb_2021.jpg` | Kiskin et al., HumBugDB, NeurIPS 2021 | arXiv:2110.07607 | CC BY 4.0 | 18 |
| `mosquitosong_2024.jpg` | Supratak et al., MosquitoSong+, *PLOS ONE* 19, 2024 | PLOS ONE | CC BY 4.0 | 8 |
| `fernandes_2021.jpg` | Fernandes, Cordeiro e Recamonde-Mendoza, 2021 | arXiv:2008.09024 | licença padrão do arXiv | 8 |
| `paim_2023.jpg` | Paim et al., 2023 | arXiv:2306.10091 | licença padrão do arXiv | 8 |
| `drbiol_2025.jpg` | Hou, Liu, Shen e Roberts, DR-BioL, 2025 | arXiv:2510.00346 | licença padrão do arXiv | 8 |
| `biodcase_2026.jpg` | Hou et al., BioDCASE 2026 | arXiv:2603.20118 | licença padrão do arXiv | 10 e 18 |
| `gong_2026.jpg` | Gong et al., 2026 | arXiv:2610.09737 | licença padrão do arXiv | 10 |
| `kapoor_narayanan_2023.jpg` | Kapoor e Narayanan, *Patterns* 4(9), 2023 (versão do arXiv) | arXiv:2207.07048 | licença padrão do arXiv | 18 |
| `../vecnet_pagina1.jpg` | Campos et al., VecNet, ACM MM 2022 | arXiv:2207.13843v2 | CC BY-NC 4.0 | 18 |

As fotos foram **recortadas para não mostrar o rosto de ninguém**, porque este repositório é público; o vídeo é de 05/11/2026 e está sem som. As referências cruzadas dentro dos slides ("slides 3 a 7") são calculadas pelo título de cada slide quando a página abre, e os desenhos de cada slide ficam protegidos: se um slide sair, a navegação continua funcionando.

Versões anteriores no Git: 53 slides, com a parte técnica completa (commit `95e5193`); 20 slides (commit `802b68f`); a versão didática de 38 slides (commit `da5616f`).

## De onde vem cada número

**Os números do detector final saem do caderno** `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb`, que é a única fonte da verdade do resultado. Se os dois divergirem, vale o caderno. Os outros números têm a fonte dita no rodapé de cada slide:

- **A trajetória** (slides 9, 10, 12 a 17) vem dos relatórios e cadernos guardados no histórico do Git: os relatórios em `reports/` até o commit `8d73f3c` (29/09 a 01/11/2026) e a versão completa do caderno (commit `592fef0`), com as §19.1 a §19.24 e todas as tentativas no Arduino. Os cadernos da fase 1 são `mosquito_wingbeat_estudo.ipynb`, `validacao_corrigida_2026_10_01.ipynb`, `confiabilidade_binaria_aedes_2026_10_01.ipynb`, `reproducao_estudos_originais_2026_10_03.ipynb` e as versões antigas do detector ternário.
- **O tom do zumbido** (slide 7) vem da §3 da versão completa do caderno (commit `924a657`).
- **As notícias** (slides 4, 5 e 23) vêm de reportagens e boletins públicos, listados no slide 25.
- **Os números dos outros trabalhos** (slides 8 a 10) são os relatados pelos autores. Os de DR-BioL e MosquitoSong+ foram reexecutados com os pesos originais em 03/10/2026 (85,26% e 92,78%), e as auditorias das partições estão em `reports/reproducao_estudos_originais_2026_10_03.md` (commit `bc14545`).

| Slide | Fonte | O que entra no slide |
|---|---|---|
| 4 | ND Mais, 11/11/2025 (dados da Secretaria Municipal de Saúde) | Florianópolis, janeiro a outubro: 11.740 casos confirmados, 283 internações e 23 mortes em 2024; 1.867, 140 e 3 em 2025 |
| 4 | ND Mais, 26/11/2026 | SC: +120% de casos prováveis nas três primeiras semanas de novembro (727 em 2026 contra 331 em 2025); a frase do secretário de Estado da Saúde sobre o El Niño |
| 5 e 23 | ND Mais, 11/11/2025 e 21/11/2025 (o segundo é conteúdo pago pela prefeitura) | 1.200 ovitrampas, uma a cada 300 m, palhetas analisadas em laboratório, monitoramento mensal |
| 8 | os 5 artigos/preprints citados (Fernandes 2021, MosquitoSong+ 2024, Joelianto 2024, DR-BioL 2025, Paim 2023) | as acurácias relatadas e a tarefa de cada artigo |
| 9 | relatório de 03/10/2026 (`reproducao_estudos_originais`) e Kapoor & Narayanan (2023) | sobreposição de gravações no notebook público de MosquitoSong+, risco de vazamento em Paim et al. (2023) e regra de divisão antes do corte |
| 10 | Hou et al., arXiv:2603.20118 (Tabela V); resultados BioDCASE 2026 Task 5; reexecução de MosquitoSong+ (03/10/2026) | BioDCASE baseline (0,88 → 0,18), melhor de 13 equipes (0,31) e MosquitoSong+ (92,8% → 0 de 107 em áudio mono de enxame) |
| 12 | relatórios de 29/09 a 01/11/2026 e caderno §4–§5 | linha do tempo de 63 dias, 5 versões reprovadas na Fase 1 (`v1: 49%`, `artigos: 0/107`, `v2–v4: 0 aprov.`, `ópticos: 12%`), salto na Fase 2 com C2 + enxames (30%, ±6 dB) e apitos sintéticos (35% no E1), e caderno final + Zenodo |
| 14 | caderno §4 | calibração C2 pelo ruído da própria armadilha vazia |
| 15 | caderno §2.7, §3 e §6 | protocolo LODO (4 rodadas, 849 janelas do Arduino com 1 dia inteiro fora e corte aninhado `t_d` com FPR ≤ 2%), base de apoio pública (5.643 gravações de 7 fontes, só treino) e prova limpa 17/11 (198 s vazia + 129 s varredura, nunca treinada) |
| 16 | versão completa do caderno (commit `592fef0`), §19.13 a §19.24 | a escada: até 25% sem o Arduino no treino, 54%, 62% (calibração C2), 69% (enxames), 81% (30/09 de ouvido), 79% (apitos), 87,6% (ConvNeXt 2D e corte aninhado) |
| 17 | caderno §2.7, §2.8 e §3; versão completa §19.13 | os 4 dias do Arduino (849 janelas, salto de até 25% para 54%); base âncora Funchal (1.867 *Aedes* e 1.077 *Culex* no mesmo sensor); + 2.699 outros mosquitos e ruídos balanceados com pesos inversos por fonte |
| 19 | caderno §1 a §7 | os 4 passos e a cascata: ConvNeXt 2D (85.113 parâmetros; 30 épocas, batch 64, AdamW lr 2e-3→1e-5 cosseno, wd 1e-2, label smooth 0,02) → CNN 1D (9.889 parâmetros; 60 épocas, batch 128, AdamW lr 1e-3, wd 1e-3, grad clip 3), média de 3 sementes, calibração C2 e regra `p_m > 0,5` e `p_a > 0,05` |
| 20 | caderno §6 | matriz de confusão 3×3 (`[[205, 9, 1], [20, 75, 1], [19, 46, 461]]`) com VP (461/526 = 88%), FN (65), FP ruído (1/215 = 0,5%) e FP outro (1/96 = 1%); por dia, 80%, 93% e 99%; AUROC 0,97 e acurácia balanceada 0,870 |
| 21 | caderno §6 e §7 | 17/11: armadilha vazia, 0 aviso em 198 segundos (191 ruído, 7 outro); varredura de tom puro, 5 em 129 |
| 23 | ficha técnica do Arduino Nano 33 BLE Sense; caderno §7 e §8; v1 no Git (commit `8e04b88`) | Cortex-M4F 64 MHz, 1 MB Flash e 256 KB SRAM; 6 redes e 285 mil parâmetros (3 × 85.113 + 3 × 9.889), ~285 KB em INT8 (~95 KB para 1 semente); ativações + STFT em SRAM a validar na placa |
| 24 | caderno §8 (limites e próximos passos) | escopo da proposta de TCC: (1) teste cego e novas espécies reais (recall ≥ 80%, FPR ≤ 2%), (2) quantização INT8 / TinyML no Cortex-M4F (inferência < 1 s), (3) validação em campo com C2 automática e alertas BLE / LoRa |

A sequência segundo a segundo do slide 21 foi recalculada a partir das notas que o caderno guarda (`cache_notebook/principal_e1_e2.json`), com a mesma regra de decisão da §6, e os totais batem com as tabelas do caderno. São ilustrações, e os slides dizem isso: as barras do slide 14 e os esquemas de quadradinhos do slide 9.

**Limites** (detalhados na §8 do caderno e resumidos no slide 20): todos os números do detector vêm dos mesmos 4 dias usados no desenvolvimento. A validação aninhada protege o limite do aviso de cada dia (`t_d`), mas não a escolha da arquitetura, da grade de limites nem do teto de 2%. Toda a classe "outro mosquito" do Arduino vem de uma única gravação (07/11), e o limite para uso em campo é baixo (`p_a > 0,05`). Hoje a placa grava e o computador decide; rodar as redes na própria placa ainda não foi testado. Falta um teste às cegas num dia novo, de preferência com outra espécie na mesma armadilha.
