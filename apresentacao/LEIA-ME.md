# Apresentação: "Zzzz… é Aedes?"

20 slides para uma apresentação de **15 minutos** (dezembro de 2026), em cinco partes. São 18 slides de conteúdo, cerca de 50 segundos cada; a capa e as referências não tomam tempo.

| Parte | Slides | Conteúdo | Tempo sugerido |
|---|---|---|---|
| 1 · o problema | 2 a 5 | A dengue em Florianópolis, com notícias recentes (slide 2); como a cidade vigia o mosquito hoje, com 1.200 ovitrampas lidas por mês (slide 3); a proposta de uma armadilha que ouve (slide 4); por que o tom do zumbido não basta e é preciso um classificador (slide 5) | 3 min |
| 2 · o que já foi feito, e por que não basta | 6 a 9 | As acurácias publicadas (slide 6); três armadilhas dos números altos: a mesma gravação dos dois lados, a base que entrega a resposta e a acurácia que esconde o raro (slide 7); o acerto fora de casa (slide 8); as cinco regras do detector próprio (slide 9) | 3 min 30 s |
| 3 · a trajetória | 10 a 12 | A linha do tempo de 29/09 a 01/12 (slide 10), as gravações no laboratório (slide 11) e a escada no Arduino, de 25% a 87,6% (slide 12) | 2 min 30 s |
| 4 · a solução final | 13 a 16 | Os dados que mais ajudaram (slide 13), os artigos que mais ajudaram (slide 14), o detector por dentro (slide 15) e uma demonstração com a saída real do caderno (slide 16) | 3 min 30 s |
| 5 · o resultado e a vigilância | 17 a 20 | O teste no Arduino do laboratório (slide 17), a armadilha que ouve na vigilância sanitária (slide 18), as referências e a conclusão | 2 min 30 s |

Nos slides 15 e 12, uma faixa **"o que quer dizer"** explica os termos técnicos. A versão anterior, com 53 slides (a parte técnica completa, os truques um por um, as lições de método e os vídeos do artigo do eLife), está no Git no commit `95e5193`; a versão didática de 38 slides está no commit `da5616f`.

- `Apresentacao_Mosquito_Interpretabilidade.html`: versão animada e autocontida (1,4 MB). Abra no navegador; setas ou clique para avançar, `f` para tela cheia. No slide 5 o conteúdo aparece **em passos**, a cada clique (há um aviso "clique ▸" no canto).
- `Apresentacao_Mosquito_Interpretabilidade.pdf`: versão estática dos 20 slides, com tudo já revelado. Para gerá-lo de novo, abra o HTML com `?static` no fim do endereço e imprima em PDF, ou rode `chromium --headless --no-pdf-header-footer --print-to-pdf=Apresentacao_Mosquito_Interpretabilidade.pdf "Apresentacao_Mosquito_Interpretabilidade.html?static"` nesta pasta.
- `fotos/` e `videos/`: as fotos e o vídeo do laboratório. A versão de 15 minutos usa as do slide 11 (`aspirador`, `aspirando`, `gelo`, `arduino_na_garrafa` e o vídeo `armadilha_arduino`); as demais e os vídeos do eLife ficaram na versão de 53 slides.
- `artigos/`: a primeira página do artigo VecNet, usada na versão de 53 slides.
- `figuras/`: a figura da demonstração (slide 16), copiada da saída do caderno (§7).

As fotos foram **recortadas para não mostrar o rosto de ninguém**, porque este repositório é público; o vídeo é de 05/11/2026 e está sem som.

## De onde vem cada número

**Os números do detector final saem do caderno** `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb`, que é a única fonte da verdade do resultado. Se os dois divergirem, vale o caderno. Os outros números têm a fonte dita no rodapé de cada slide:

- **A trajetória** (slides 7, 8, 10, 12 e 13) vem dos relatórios e cadernos guardados no histórico do Git: os relatórios em `reports/` até o commit `8d73f3c` (29/09 a 01/11/2026) e a versão completa do caderno (commit `592fef0`), com as §19.1 a §19.24 e todas as tentativas no Arduino. Os cadernos da fase 1 são `mosquito_wingbeat_estudo.ipynb`, `validacao_corrigida_2026_10_01.ipynb`, `confiabilidade_binaria_aedes_2026_10_01.ipynb`, `reproducao_estudos_originais_2026_10_03.ipynb` e as versões antigas do detector ternário.
- **O tom do zumbido** (slide 5) vem da §3 da versão completa do caderno (commit `924a657`).
- **As notícias** (slides 2, 3 e 18) vêm de reportagens e boletins públicos, listados no slide 19.
- **Os números dos outros trabalhos** (slides 6 a 8) são os relatados pelos autores. Os de DR-BioL e MosquitoSong+ foram reexecutados com os pesos originais em 03/10/2026 (85,26% e 92,78%), e as auditorias das partições estão em `reports/reproducao_estudos_originais_2026_10_03.md` (commit `bc14545`).

| Slide | Fonte | O que entra no slide |
|---|---|---|
| 2 | ND Mais, 11/11/2025 (dados da Secretaria Municipal de Saúde) | Florianópolis, janeiro a outubro: 11.740 casos confirmados, 283 internações e 23 mortes em 2024; 1.867, 140 e 3 em 2025 |
| 2 | ND Mais, 26/11/2026 | SC: 727 casos prováveis nas três primeiras semanas de novembro de 2026, contra 331 em 2025; a frase do secretário de Estado da Saúde sobre o El Niño |
| 2 | DIVE/SC, informe epidemiológico 09/2026 (dados até 31/08/2026) | 53.548 focos de *Aedes aegypti* em 256 municípios; 190 dos 295 municípios infestados |
| 3 e 18 | ND Mais, 11/11/2025 e 21/11/2025 (o segundo é conteúdo pago pela prefeitura) | 1.200 ovitrampas, uma a cada 300 m, palhetas analisadas em laboratório, monitoramento mensal |
| 6 | os trabalhos citados, o caderno *Mosquito_v2* recebido em 14/10 e a nossa cascata de outubro | as acurácias relatadas |
| 7 | relatórios de 01/10, 03/10, 14/10, 20/10 e 01/11/2026 | 360 de 360 janelas de prova vindas de gravações do treino; AUROC de 0,998 para reconhecer a base de Torres; 89% de acerto respondendo sempre "não é *Aedes*" |
| 8 | Hou et al., arXiv:2603.20118 (Tabela V); Gong et al., arXiv:2610.09737; relatórios de 03/10, 20/10 e 01/11/2026 | o acerto "em casa" contra o acerto num lugar novo |
| 12 | versão completa do caderno (commit `592fef0`), §19.13 a §19.24 | a escada: até 25% sem o Arduino no treino, 54%, 62% (calibração C2), 69% (enxames), 81% (30/09 de ouvido), 79% (apitos), 87,6% (ConvNeXt 2D e corte aninhado) |
| 13 | caderno §2.7, §2.8 e §3; versão completa §19.13, §19.23 e §19.24 | os 4 dias do Arduino (849 janelas); as 5.643 gravações públicas do estágio 2 por fonte; o que atrapalhou |
| 15 | caderno §1 a §7 | a cascata: ConvNeXt 2D (85.113 parâmetros) e CNN 1D (9.889), calibração C2 e a regra p_m > 0,5 e p_a > t_d |
| 16 | caderno §7 | `prever_wav_arduino(ARQ_VARR, ARQ_AMB17)`: armadilha vazia 0/198 e varredura 5/129 em alarme; a figura de p_m e p_a segundo a segundo |
| 17 | caderno §6 | 88% (87,6%) dos segundos de *Aedes* viram aviso, contra 1 em 215 do ruído e 1 em 96 do outro mosquito; por dia, 80%, 93% e 99% |
| 18 | ficha técnica do Arduino Nano 33 BLE Sense; caderno §7 e §8; v1 no Git (commit `8e04b88`) | 6 redes e 285 mil parâmetros (3 × 85.113 + 3 × 9.889), cerca de 285 KB em 8 bits, contra 1 MB de memória de programa e 256 KB de RAM; o classificador INT8 de 892 bytes da v1 |

São ilustrações, e os slides dizem isso: as faixas de tom do slide 5 vêm de uma conta da versão completa, e os quadradinhos do slide 7 são esquemas.

**Limites** (detalhados na §8 do caderno e ditos nos slides 17 e 18): todos os números do detector vêm dos mesmos 4 dias usados no desenvolvimento. A validação aninhada protege o limite do aviso de cada dia (`t_d`), mas não a escolha da arquitetura, da grade de limites nem do teto de 2%. Toda a classe "outro mosquito" do Arduino vem de uma única gravação (07/11), e o limite para uso em campo é baixo (`p_a > 0,05`). Hoje a placa grava e o computador decide; rodar as redes na própria placa ainda não foi testado. Falta um teste às cegas num dia novo, de preferência com outra espécie na mesma armadilha.

## Como montar de novo

O HTML é um arquivo só, com fontes, fotos e vídeo embutidos em base64. Os blocos de desenho de cada slide ficam protegidos: se um slide sair, o desenho dele é pulado e a navegação continua funcionando.
