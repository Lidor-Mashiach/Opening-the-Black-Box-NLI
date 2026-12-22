"""eval_metrics - all evaluation metrics used by Phase A and Phase B.

One file per metric, each faithful to the formula its source paper defines.

Output-consistency metrics (all scored against the GOLD label, and all at the
level of the HYPOTHESIS rather than the individual paraphrase row)
    relaxed_fooling_rate       Arakelyan et al. 2024 (anchor paper), Eq. 3
    strict_fooling_rate        Arakelyan et al. 2024 (anchor paper), Eq. 4
    paraphrastic_consistency   Srikanth et al. 2024, Eq. 2
    pattern_accuracy           Zgreaban et al. 2025 (MERGE), after
                               Abzianidze et al. 2023

Internal-representation metrics
    layer_distance             per-layer cosine geometry (this work)
    dknn_credibility           Papernot & McDaniel 2018, Deep k-NN, with one
                               documented adaptation - see that module

The *_per_row helpers are diagnostic companions, NOT the literature
definitions: they answer "how often does one reworded input flip the answer"
rather than "how often is a hypothesis breakable by at least one of its
rewordings". Report the hypothesis-level values.
"""
from .relaxed_fooling_rate import relaxed_fooling_rate, relaxed_fooling_rate_per_row
from .strict_fooling_rate import strict_fooling_rate, strict_fooling_rate_per_row
from .paraphrastic_consistency import paraphrastic_consistency
from .pattern_accuracy import pattern_accuracy, pattern_accuracy_family
from .layer_distance import (
    pairwise_layer_distances,
    mean_distance_profile,
    distance_threshold_per_layer,
    first_crossing_layer,
    layer_region,
)
from .dknn_credibility import (
    DkNN,
    credibility_from_neighbor_labels,
    credibility_drop,
    anomalous_drop_threshold,
    select_best_k,
    diagnose_credibility_scenario,
)
