# Apresentação: "Zzzz… é Aedes?"

Versão **para leigos** (24 slides), atualizada para o caderno enxuto, que guarda só a dupla campeã. Conta a história do projeto sem entrar em código. Pouco texto por slide, uma ideia por vez, e animações: o mosquito voando, o zumbido como onda, o som virando imagem, os exemplos entrando na "máquina", os dois especialistas, números que contam e gráficos que crescem. Há botões para ouvir sons sintéticos (um zumbido, um enxame e um apito).

- `Apresentacao_Mosquito_Interpretabilidade.html`: versão animada e autocontida. Abra no navegador; setas ou clique para avançar, `f` para tela cheia. Nos slides 6, 10, 16, 18 e 20 o conteúdo aparece **em passos**, um a cada clique (há um aviso "clique ▸" no canto).
- `Apresentacao_Mosquito_Interpretabilidade.pdf`: versão estática, com tudo já revelado.
- `videos/`: os vídeos usados nos slides (ver abaixo).
- `fotos/`: as fotos do laboratório usadas nos slides 12 a 14, já recortadas e comprimidas.

As versões anteriores continuam no histórico do Git: a versão para leigos que acompanhava o caderno completo (23 slides, commit `baa72ef`) e a versão técnica (30 slides, com modelos, métricas e código, commit `4cab181`).

**Todos os números dos slides saem do caderno** `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb`, que é a única fonte da verdade do projeto. Se os dois divergirem, vale o caderno. Uma exceção, dita no rodapé dos próprios slides: o tom do zumbido (slides 5 e 6, cerca de 400 batidas por segundo e as faixas de tom que se misturam) vem da §3 da versão completa do caderno, guardada no Git (commit `924a657`), porque o caderno enxuto não refaz essa conta. Também são ilustrações, e os slides dizem isso: a "foto do som" pintada à esquerda no slide 8, as barras do slide 16 e as ondas do slide 17. Os sons dos botões (slides 5 e 17) são sintéticos.

## Vídeos

Os quatro vídeos (`videos/`) vêm de Mukundarajan H., Hol F. J. H., Castillo E. A., Newby C., Prakash M. *Using mobile phones as acoustic sensors for high-throughput mosquito surveillance*. **eLife** 6:e27854 (2017), [doi:10.7554/eLife.27854](https://doi.org/10.7554/eLife.27854), licença **CC BY 4.0**. Foram recortados e comprimidos (vídeos 2, 3, 4 e 5 do artigo). Estão embutidos no HTML (WebM e MP4), que continua funcionando offline como arquivo único; nos slides, cada vídeo toca sozinho, sem som, quando o slide abre.

| Arquivo | Slide | Conteúdo |
|---|---|---|
| `asa_camera_lenta` | 4 | *Culex tarsalis* filmado a 10 kHz, mostrado 100× mais devagar |
| `gravando_garrafa`, `gravando_decolagem` | 7 | Gravação com celular: mosquito na garrafa e decolando |
| `espectrograma_ao_vivo` | 8 | Espectrograma de *Anopheles gambiae* sendo montado |


## Fotos e vídeo do laboratório

Os slides 12 a 14 usam dez fotos e um vídeo curto feitos no laboratório durante as gravações: a bancada, os potes da criação, o aspirador, os mosquitos adormecidos no frio, a armadilha (uma garrafa cortada com o Arduino dentro) e o computador gravando. Duas fotos mostram a data na tela do computador (05/11/2026 e 21/10/2026); o vídeo é de 05/11/2026. As fotos foram **recortadas para não mostrar o rosto de ninguém**, porque este repositório é público. O vídeo `videos/armadilha_arduino.mp4` está sem som.

## Como a apresentação se liga ao caderno

| Slides | Assunto | Seção do caderno |
|---|---|---|
| 5 e 6 | o zumbido é uma nota (cerca de 400 batidas por segundo); os tons das espécies se misturam | §3 da versão completa (commit `924a657`) |
| 8 | o som vira imagem: a "foto do som" de 32 × 63 pontos que o especialista 1 olha | §4 |
| 9 | aprender com exemplos: 2.167 Aedes, 3.050 outros mosquitos e 426 ruídos (5.643 gravações públicas) | §2 |
| 10 | duas perguntas, dois especialistas: "tem mosquito?" (ConvNeXt 2D, 85.113 parâmetros) e "é Aedes?" (CNN 1D, 9.889 parâmetros); só avisa quando os dois dizem sim | §4, §5 e §6 |
| 11 | hoje a placa grava e o computador decide | §7 |
| 12 a 14 | fotos e vídeo do laboratório: a criação, a preparação da armadilha e a gravação | §3 (de onde vêm as gravações) |
| 15 | a prova: um dia inteiro de fora por vez, e o limite do aviso escolhido só com os outros dias; 17/11 nunca entrou no estudo | §3 e §6 |
| 16 | truque 1: calibrar cada sessão pelo seu próprio ruído, os trechos sem mosquito (calibração C2) | §4, §5 e §7 |
| 17 | truque 2: enxames sintéticos (de 2 a 6 zumbidos somados) e tons sintéticos (35% dos ruídos) | §4 e §5 |
| 18 | truque 3: 30/09 segundo a segundo, com o gabarito automático (26 segundos de "ruído"), o de quem ouviu e a resposta da máquina com 30/09 fora do estudo (aviso em 86 dos 87 segundos de Aedes, até em 21 dos 22 "ruídos" do gabarito automático) | §3 e §6 |
| 19 | resultado no Arduino: 88% (87,6%) dos segundos de Aedes viram aviso, contra 1 em 215 do ruído e 1 em 96 do outro mosquito; por dia, 80%, 93% e 99% | §6 |
| 20 | 17/11 segundo a segundo: armadilha vazia, 0 aviso em 198 segundos; varredura de tom puro, 5 em 129 | §6 e §7 |
| 22 | o que falta | §8 |

As sequências segundo a segundo dos slides 18 e 20 foram recalculadas a partir das notas que o caderno guarda (`cache_notebook/principal_e1_e2.json`), com a mesma regra de decisão da §6, e os totais batem com as tabelas do caderno (461/526, 1/215, 1/96, 0/198 e 5/129). O gabarito automático de 30/09 é a regra da §3 (`separar_janelas`), que o caderno ainda calcula antes de trocar pelo rótulo de quem ouviu.

Em relação à versão anterior, saíram os slides apoiados em seções que o caderno enxuto não tem mais: o resultado na base pública (de cada 100 avisos, 76 eram Aedes; de cada 100 Aedes, 52 avisados; antigas §11 e §12), a importância de cada faixa do som (antiga §15) e a escada 54% → 62% → 69% → 81% do Arduino (antigas §19.16 a §19.19).

**Limites** (detalhados na §8 do caderno e ditos nos slides 19 e 22): todos os números vêm dos mesmos 4 dias usados no desenvolvimento. A validação aninhada protege o limite do aviso de cada dia (`t_d`), mas não a escolha da arquitetura, da grade de limites nem do teto de 2%. Toda a classe "outro mosquito" do Arduino vem de uma única gravação (07/11), e o limite para uso em campo é baixo (`p_a > 0,05`). Cada sessão nova precisa gravar alguns segundos de armadilha vazia, em arquivo separado, para a calibração. Falta um teste às cegas num dia novo, de preferência com outra espécie na mesma armadilha.
