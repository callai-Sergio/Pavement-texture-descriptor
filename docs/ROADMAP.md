# Roadmap do TextureLab

Estado em 2026-12-07: core 3.6.0 (parâmetros de feature e PSD do topo para o artigo B). `Resultados_v3.6` a calcular; até lá `Resultados_v3.5` é o resultado atual.

## Em aberto

- [ ] Calcular `Resultados_v3.6` nos 80 scans e conferir que todas as colunas da v3.5 têm diferença 0 (MPD, SL5_Sa, SL5_Sdr_pct no mínimo).
- [ ] Validar Spd e Spc em 2 ou 3 scans contra uma referência (MountainsMap ou softgauges ISO 25178-71), com a mesma configuração (S 0,05 mm, L 5 mm, poda de Wolf 5 % de Sz, vizinhança de 8).
- [ ] Grandezas do simulador (`SIM_area_contato_pct`, `SIM_vol_agua_mm3_mm2`, `SIM_t_drenagem_s`): esperando a definição de carga, borracha, modelo de contato, lâmina de água e critérios.
- [ ] Resolução lateral óptica do 3dT: decide se a cadeia MICRO (e `MICRO_Spd`/`MICRO_Spc`) entra nos testes principais.
- [ ] Exportar a tabela SRT (pêndulo) junto com as superfícies, para a aba Pêndulo do simulador (precisa ser anonimizada; ISO 4 não tem dado de pêndulo).
- [ ] Se o simulador precisar de mais perfis ou cadeias para a aba Filtros, ampliar `tools/exportar_superficies.py` (formato em `docs/FORMATO_SUPERFICIES.md`).
- [ ] Visualizador no servidor: não há mais serviço systemd. Decidir se volta a ter um serviço ou se fica só no PC.

## Convenções

- Uma branch e um PR por mudança; versão em `pyproject.toml` e linha no `CHANGELOG.md`.
- Mudou o core → recalcular com `servidor.sh iniciar dados/LAZ dados/Resultados_vX.Y` e manter só as duas últimas versões de resultados.
