Feature: Blockage warning
  As a drainage maintenance operator
  I want a warning only when a drain is actually blocked
  So that crews are sent to blocked gullies and not to clear drains in heavy rain

  Background:
    Given the provisional blockage rule
      | q_min_lpm | dh_min_cm | rise_min_cm_s | dh_strong_cm | t_persist_s |
      | 1.0       | 2.0       | 0.10          | 3.0          | 10          |

  Scenario: Clear drain in normal flow
    Given water flows at 2.5 L/min
    And the upstream depth is 1.6 cm and the downstream depth is 1.3 cm for 60 seconds
    When the blockage rule is applied
    Then no blockage warning is raised

  Scenario: Heavy rain in a clear drain
    Given water flows at 6.5 L/min
    And the upstream depth is 2.8 cm and the downstream depth is 2.3 cm for 60 seconds
    When the blockage rule is applied
    Then no blockage warning is raised

  Scenario: Partial blockage backs water up
    Given water flows at 3.0 L/min
    And the upstream depth is 1.6 cm and the downstream depth is 1.3 cm for 30 seconds
    And then the upstream depth is 5.0 cm and the downstream depth is 0.6 cm for 30 seconds
    When the blockage rule is applied
    Then a blockage warning is raised 9 seconds after the depths change

  Scenario: A short splash does not raise a warning
    Given water flows at 2.5 L/min
    And the upstream depth is 1.6 cm and the downstream depth is 1.3 cm for 60 seconds
    And a splash adds 5.0 cm to the upstream reading for 3 seconds
    When the blockage rule is applied
    Then no blockage warning is raised

  Scenario: The pump is off
    Given water flows at 0.0 L/min
    And the upstream depth is 5.0 cm and the downstream depth is 0.6 cm for 60 seconds
    When the blockage rule is applied
    Then no blockage warning is raised