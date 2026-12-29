"""Which rows every arm adds to the training split.

Read from Predictions-Export.zip, the row values of Phase A that are kept in git,
and from augmentation_bank.csv.

    no-data           nothing
    repeat-data       as many rows as `targeted` adds, from the original training split itself
    targeted          the hypotheses with an anomalous drop of Credibility, as in Phase B
    random            the same number of hypotheses, drawn at random, as in Phase B
    low-credibility   the hypotheses with the lowest Credibility, until they have as many rows as `targeted`

The cut to the row budget is the function of Phase B, trim_to_budget.
"""
import control_paths                                 # first, it sets the import path
import held_out                                      # and this one sets the paths of the project
import numpy as np
import pandas as pd
from control_paths import arm_seed

from common.config_loader import dataset_dir, load_config

PHASE_B = held_out.PIPELINE_DIR / "PhaseB"
EXPECTED = control_paths.HERE / "expected_selections.csv"
NOT_IN_POPULATION = 65535
FROM_THE_BANK = ("targeted", "random", "low-credibility")

trim_to_budget = held_out.load_script(PHASE_B / "Step-1_Arm-Budget" / "compute_arm_budget.py").trim_to_budget


def augmentation_bank(dataset):
    """The paraphrases that are used for training only."""
    path = dataset_dir(load_config(dataset_key=dataset)) / "paraphrases" / "augmentation_bank.csv"
    bank = pd.read_csv(path, keep_default_na=False)
    bank["pair_id"] = bank["pair_id"].astype(str)
    return bank


class Selection:
    """The hypotheses and the rows of the arms of one combination."""

    def __init__(self, model, dataset, bank=None):
        export = held_out.PhaseAExport(dataset)
        self.bank = augmentation_bank(dataset) if bank is None else bank
        in_population = export("prediction", model) != -1
        rows = export("hypothesis_of_row")[in_population]
        anomalous = export("anomalous", model)[in_population] == 1
        credibility = export("credibility_count", model)

        # the population in the order in which its hypotheses first appear in the rows
        places, first = np.unique(rows, return_index=True)
        self.order = places[np.argsort(first)]
        if (credibility[self.order] == NOT_IN_POPULATION).any():
            raise ValueError(f"{model} x {dataset}: a hypothesis of the population has no Credibility")
        self.population = export.pair_id[self.order]
        self.credibility = credibility[self.order].astype(np.int64)
        targeted = export.pair_id[np.unique(rows[anomalous])]
        drawn = np.random.default_rng(arm_seed("random")).choice(
            self.population.astype(object), size=len(targeted), replace=False)
        self.hypotheses = {"targeted": set(targeted), "random": set(drawn)}
        self.available = {arm: int(self.bank["pair_id"].isin(ids).sum()) for arm, ids in self.hypotheses.items()}
        self.budget = min(self.available.values())   # what targeted and random add, both cut to the smaller one
        self.hypotheses["low-credibility"] = self._lowest()

    def _lowest(self):
        """The lowest Credibility first, ties in a random order, until the rows reach the budget."""
        tie = np.random.default_rng(arm_seed("low-credibility")).permutation(len(self.population))
        order = np.lexsort((tie, self.credibility))
        rows_of = self.bank["pair_id"].value_counts().reindex(self.population[order], fill_value=0).to_numpy()
        needed = int(np.searchsorted(np.cumsum(rows_of), self.budget)) + 1
        return set(self.population[order[:needed]])

    def table_row(self):
        """The numbers of gate 4."""
        return {"population": len(self.population), "selected": len(self.hypotheses["targeted"]),
                "rows_targeted": self.available["targeted"], "rows_random": self.available["random"],
                "added_rows": self.budget}

    def added(self, arm, train):
        """The rows that this arm adds: premise, paraphrase and label. `train` is the original training split."""
        if arm in FROM_THE_BANK:
            mine = self.bank[self.bank["pair_id"].isin(self.hypotheses[arm])].copy()
            return trim_to_budget(mine, self.budget)
        source = train.rename(columns={"hypothesis": "paraphrase"})[["premise", "paraphrase", "label"]]
        if arm == "no-data":
            return source.iloc[:0]
        copies, rest = divmod(self.budget, len(source))
        drawn = np.random.default_rng(arm_seed("repeat-data")).choice(len(source), size=rest, replace=False)
        return pd.concat([source] * copies + [source.iloc[drawn]], ignore_index=True)

    def selected(self, arm):
        """How many hypotheses the arm selects. None for an arm that selects none."""
        return len(self.hypotheses[arm]) if arm in FROM_THE_BANK else None


def expected(model, dataset):
    """The row of this combination in the table of gate 4."""
    table = pd.read_csv(EXPECTED)
    row = table[(table["model"] == model) & (table["dataset"] == dataset)].iloc[0]
    return {name: int(row[name]) for name in ("population", "selected", "rows_targeted", "rows_random", "added_rows")}


def ran_in_phase_b(model, dataset):
    """False for the two combinations that the rule of Phase A left out on this seed."""
    table = pd.read_csv(EXPECTED)
    return bool(table[(table["model"] == model) & (table["dataset"] == dataset)]["ran_in_phase_b"].iloc[0])
