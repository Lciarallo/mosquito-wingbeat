# Dados do projeto (dataset público no Zenodo)

Os áudios e caches usados pelo caderno `notebooks/detector_ternario_treinamento_teste_aplicacao.ipynb` estão no Zenodo,
no registro [24720733](https://zenodo.org/records/24720733), em partes `dados_publicos.tar.zst.part-*` com o arquivo
`SHA256SUMS`. Eles não ficam no Git porque são grandes demais. Para citar: DOI [10.5281/zenodo.24720733](https://doi.org/10.5281/zenodo.24720733).

**Como obter:** a §0.9 do caderno baixa tudo em fluxo, confere o SHA-256 de cada parte e extrai na pasta do projeto
(automático no Google Colab; na sua máquina, mude `BAIXAR_DADOS_LOCAL` para `True`). À mão, na raiz de um clone:

```bash
for f in SHA256SUMS dados_publicos.tar.zst.part-000 dados_publicos.tar.zst.part-001; do curl -L -o "../$f" "https://zenodo.org/records/24720733/files/$f?download=1"; done
(cd .. && sha256sum -c SHA256SUMS) && cat ../dados_publicos.tar.zst.part-* | zstd -d | tar -x
```

Tamanho: 2,1 GB compactado, 4,7 GB extraído (6.330 arquivos).

## Conteúdo

| Pasta | O que é |
|---|---|
| `data/raw/`, `data/external/humbug/`, `data/external/reliability_2026_10_01/`, `data/external/additional/` | os 6.106 áudios da base pública citados no manifesto `data/metadata/ternary_segments.csv.gz` |
| `data/external/torres_2025/Dataset/Melspec.json` | os 300 espectrogramas de *Aedes* publicados por Torres et al. (2025) |
| `data/external/arduino_lab_2026_10/`, `…_2026_11_05/`, `…_2026_11_07/`, `…_2026_11_17/` | as gravações do Arduino feitas no laboratório (30/09, 21/10, 05/11, 07/11 e 17/11/2026) |
| `cache_notebook/` | tabelas de atributos, notas OOF e modelo de campo da execução de 28/11/2026, que reproduzem os números publicados com `RETREINAR = False` |

## Licenças e citações

Cada base pública continua sob a licença da fonte original; quem usar estes arquivos deve citar a fonte e seguir essa licença.

| Base | Fonte original | Licença | Citação |
|---|---|---|---|
| Dryad / Abuzz | doi:10.5061/dryad.98d7s | CC0 1.0 (padrão do Dryad) | Mukundarajan H. et al. *eLife* 6:e27854, 2017 |
| HumBugDB | doi:10.5281/zenodo.4904800 | conforme o registro no Zenodo | Kiskin I. et al. *HumBugDB*, NeurIPS Datasets and Benchmarks, 2021 |
| ESC-50 | github.com/karolpiczak/ESC-50 | CC BY-NC 3.0 (uso não comercial) | Piczak K.J. *ESC*, ACM Multimedia, 2015 |
| Funchal | figshare, ligado a *Scientific Data* 7:382 | conforme o registro no figshare | Vasconcelos D. et al., 2020 |
| MosquitoSong+ | github.com/akaraspt/mosquitosongp | conforme o repositório original | Supratak A. et al. *PLOS ONE* 19, 2024 |
| UFRGS | github.com/ComputerNetworks-UFRGS/Aedes_Detector_Smartphone_App_Paper | conforme o repositório original | Paim K.O. et al., arXiv:2306.10091, 2023 |
| Torres | github.com/NakanoMariko/Dengue-Infected-Mosquito-Detection | conforme o repositório original | Torres I. et al. *IEEE Latin America Transactions* 23(2), 2025 |
| Gravações do Arduino (laboratório) | este projeto | CC BY 4.0, publicadas com autorização do laboratório | Ciarallo L.E.N., *mosquito-wingbeat*, 2026 |
| `cache_notebook/` (derivados) | este projeto | CC BY 4.0; o que deriva de uma base segue também a licença dela | Ciarallo L.E.N., *mosquito-wingbeat*, 2026 |

O backup privado completo (`mosquito-wingbeat-backup`, ver `.dados-backup.md`) continua existindo como cópia de segurança, com
arquivos que não fazem parte desta release (arquivos `.rar` originais, histórico Git e ambiente).
