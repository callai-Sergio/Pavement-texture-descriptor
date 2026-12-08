# Roadmap do TextureLab

Estado em 2026-12-08: core 3.6.0 (parâmetros de feature e PSD do topo para o artigo B). `Resultados_v3.6` é o resultado atual (80/80, calculado em 2026-12-07; todas as colunas da v3.5 com diferença 0).

## Em aberto

- [ ] Validar Spd e Spc em 2 ou 3 scans contra uma referência (MountainsMap ou softgauges ISO 25178-71), com a mesma configuração (S 0,05 mm, L 5 mm, poda de Wolf 5 % de Sz, vizinhança de 8).
- [ ] Resolução lateral óptica do 3dT: decide se a cadeia MICRO (e `MICRO_Spd`/`MICRO_Spc`) entra nos testes principais.
- [ ] Exportar a tabela SRT (pêndulo) junto com as superfícies, para a aba Pêndulo do simulador (precisa ser anonimizada; ISO 4 não tem dado de pêndulo).
- [ ] Se o simulador precisar de mais perfis ou cadeias para a aba Filtros, ampliar `tools/exportar_superficies.py` (formato em `docs/FORMATO_SUPERFICIES.md`).
- [ ] Visualizador no servidor: não há mais serviço systemd. Decidir se volta a ter um serviço ou se fica só no PC.

As grandezas físicas do simulador (área de contato, água retida, drenagem) não são calculadas aqui: o simulador é outro projeto (pavement-texture-simulator), que lê as superfícies exportadas por `tools/exportar_superficies.py`.

## Convenções

- Uma branch e um PR por mudança; versão em `pyproject.toml` e linha no `CHANGELOG.md`.
- Mudou o core → recalcular com `servidor.sh iniciar dados/LAZ dados/Resultados_vX.Y` e manter só as duas últimas versões de resultados.
