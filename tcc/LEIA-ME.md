# TCC: Ensinando uma máquina a ouvir mosquitos

Monografia de especialização sobre o detector acústico de *Aedes aegypti* deste repositório, escrita em LaTeX com a classe
[abnTeX2](https://www.abntex.net.br/), que segue as normas da ABNT (NBR 14724, NBR 6023, NBR 10520, NBR 6024, NBR 6027 e NBR 6028).

- **PDF pronto:** [`tcc.pdf`](tcc.pdf)
- **Arquivo principal:** [`tcc.tex`](tcc.tex) (capa, folha de rosto, ficha, folha de aprovação, resumo, abstract, listas e sumário)
- **Capítulos:** [`capitulos/`](capitulos/), um arquivo por capítulo, mais os apêndices
- **Referências:** [`referencias.bib`](referencias.bib), formatadas pelo `abntex2cite` (sistema autor-data)
- **Figuras:** [`figuras/`](figuras/), com as fotos do laboratório e as saídas do caderno; os gráficos de barras, linhas do tempo e diagramas são desenhados em TikZ/PGFPlots dentro dos próprios capítulos

## Estrutura

| Parte | Arquivo |
|---|---|
| 1 Introdução | `capitulos/01_introducao.tex` |
| 2 Fundamentação teórica | `capitulos/02_fundamentacao.tex` |
| 3 Trabalhos relacionados | `capitulos/03_trabalhos_relacionados.tex` |
| 4 Materiais e métodos | `capitulos/04_materiais_metodos.tex` |
| 5 Trajetória experimental: as estratégias empregadas | `capitulos/05_trajetoria.tex` |
| 6 O detector final | `capitulos/06_detector.tex` |
| 7 Resultados | `capitulos/07_resultados.tex` |
| 8 Discussão | `capitulos/08_discussao.tex` |
| 9 Conclusão | `capitulos/09_conclusao.tex` |
| Apêndices A (hiperparâmetros), B (catálogo de todas as estratégias) e C (reprodução, dados e licenças) | `capitulos/apendices.tex` |

## Como compilar

Com uma distribuição TeX completa (TeX Live ou MiKTeX, com `abntex2`, `pgfplots` e as fontes Times):

```bash
cd tcc
pdflatex tcc.tex
bibtex tcc
pdflatex tcc.tex
pdflatex tcc.tex
```

ou simplesmente `latexmk -pdf tcc.tex`. No Overleaf, envie a pasta `tcc/` inteira e escolha o compilador pdfLaTeX.

## O que ainda precisa ser conferido ou preenchido

1. **Dados institucionais** (início de `tcc.tex`): nome exato do curso, título conferido (hoje: Especialista em Computação Científica voltada à Indústria), câmpus e cidade.
2. **Folha de aprovação:** nomes e instituições da banca e a data da defesa.
3. **Ficha catalográfica:** o quadro atual é um rascunho; a versão oficial é feita pela biblioteca do IFSC, que também atribui os números de classificação.
4. **Agradecimentos:** há um texto sugerido (orientador, laboratório, Vigilância em Saúde e autores das bases); revise e, se quiser, nomeie as pessoas e o laboratório.
5. **Fotos da vigilância:** estão creditadas como "Acervo do autor"; se forem de outra pessoa ou da prefeitura, troque a fonte.
6. **Referências a conferir:** Torres et al. (2025) e as notícias do ND Mais e o informe da DIVE, que estão sem endereço eletrônico.
7. **Espécie de 07/11:** o texto a trata como "não confirmada"; se o laboratório confirmar a espécie, atualize as menções.
