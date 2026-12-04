# Stochastic Strategic Demand-Capacity Balancing Using Model-Free Reinforcement Learning

Public paper page, conference materials, and code and data for:

**Lucas Orbolato Carvalho and Mayara Condé Rocha Murça, “Stochastic Strategic Demand-Capacity Balancing Using Model-Free Reinforcement Learning,” 45th Digital Avionics Systems Conference (DASC), 2026.**

The work was selected as a **DASC 2026 Student Research Competition finalist** (Paper ID 276).

## Public materials

- Published paper / DOI: https://doi.org/10.1109/dasc70579.2026.11788058
- Project page: https://orbolato.github.io/Strategic-DCB-RL/
- Paper PDF: https://orbolato.github.io/Strategic-DCB-RL/paper.pdf
- Poster: https://orbolato.github.io/Strategic-DCB-RL/poster.pdf
- Presentation slides: https://orbolato.github.io/Strategic-DCB-RL/slides.pdf
- Code and data: [`code/`](code/) (instructions in [`code/README.md`](code/README.md))
- Provenance and reproducibility boundaries: [`PROVENANCE.md`](PROVENANCE.md)
- Author publication hub: https://orbolato.github.io/publications/

## Repository scope

This repository has two parts:

- **Project page** (repository root): the public paper, poster, presentation slides, and scholarly metadata used by the website. It is deployed to GitHub Pages by `.github/workflows/deploy-pages.yml`.
- **Code and data** ([`code/`](code/)): the reinforcement-learning environments, experiment scripts, canonical processed inputs, and data-preparation pipelines for both case studies (conventional ATM at SBGR and UAM). The `code/` folder is intentionally excluded from the deployed website artifact.

## Reproducibility scope

The public package contains the canonical inputs needed by the two main experiment scripts, but it does **not** contain archived trained policies. The scripts therefore retrain policies when no saved model is present. A fixed PPO seed is documented in the code, but exact equality of newly trained neural-network weights or reported numerical outputs is not guaranteed across operating systems, hardware, or library builds.

The experiment scripts expose two selectable training configurations: **S1** (default: entropy coefficient 0 with linear queue/configuration-switch training penalties) and **S2** (entropy coefficient 0.01 with quadratic-form queue/configuration-switch training penalties). Reported tactical costs use the same quadratic evaluation cost in both settings. An optional forecast check (`--forecast-check`) keeps the policy's ground delays only when they reduce the tactical cost of the day on the forecast; see [`code/README.md`](code/README.md#training-settings-and-the-forecast-check). A `--zeta` option, added after publication, sets the exponent of the prior in the weather scenario rule; its default, 0, is the published rule (see the [note on the sampling rule](code/README.md#note-on-the-weather-scenario-sampling-rule)).

Some upstream reconstruction paths require source material that is intentionally not redistributed. In particular, raw BIMTRA movement records and raw Flightradar24 track files are excluded. The shipped experiment inputs remain usable without those restricted/external raw records. See [`PROVENANCE.md`](PROVENANCE.md) and [`code/data/README.md`](code/data/README.md) for the detailed boundary.

## Citation

Machine-readable citation metadata are provided in `CITATION.cff`. When referring to the research results or using the code and data, cite the conference paper rather than the repository.

## License and source terms

No software or data license is asserted by this repository. Source datasets remain subject to the terms of their original providers.

## Related work

For the broader research portfolio, including journal articles and companion code repositories, see:

https://orbolato.github.io/publications/
