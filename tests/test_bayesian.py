import numpy as np
import pytest

from prob_wins.bayesian import BayesianComparisonResult, compare_paired_win_rates_bayesian
from prob_wins.utils.outcome_counter import ComparisonOutcomes


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def run(wins, ties, losses, seed=0, **kwargs):
    return compare_paired_win_rates_bayesian(
        wins,
        ties,
        losses,
        seed=seed,
        **kwargs,
    )


def _generate_mixed_cases():
    """Reproduce the same scenario generator used in the frequentist tests."""
    rng = np.random.default_rng(42)

    scenarios = [
        ("win_heavy_small",   10, 0.60, 0.20, 0.20),
        ("loss_heavy_small",  10, 0.20, 0.60, 0.20),
        ("tie_heavy_small",   10, 0.15, 0.15, 0.70),
        ("balanced_small",    10, 0.34, 0.33, 0.33),
        ("win_heavy_large",  100, 0.60, 0.20, 0.20),
        ("loss_heavy_large", 100, 0.20, 0.60, 0.20),
        ("tie_heavy_large",  100, 0.15, 0.15, 0.70),
        ("balanced_large",   100, 0.34, 0.33, 0.33),
    ]

    cases = []
    for label, n, pw, pl, pt in scenarios:
        wins, losses, ties = rng.multinomial(n - 3, [pw, pl, pt])
        wins, losses, ties = int(wins) + 1, int(losses) + 1, int(ties) + 1
        cases.append(pytest.param((wins, ties, losses), id=label))

    return cases


@pytest.fixture
def all_wins():
    return run(wins=20, ties=0, losses=0)


@pytest.fixture
def all_losses():
    return run(wins=0, ties=0, losses=20)


@pytest.fixture
def all_ties():
    return run(wins=0, ties=20, losses=0)


@pytest.fixture(params=_generate_mixed_cases())
def mixed(request):
    wins, ties, losses = request.param
    return run(wins, ties, losses)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

class TestReturnType:
    def test_returns_dataclass(self, mixed):
        assert isinstance(mixed, BayesianComparisonResult)

    def test_frozen(self, mixed):
        with pytest.raises(Exception):
            mixed.prob_win_median = 99.0


# ---------------------------------------------------------------------------
# Function signature: counts are positional, options are keyword-only
# ---------------------------------------------------------------------------

class TestSignature:
    def test_positional_counts(self):
        r = compare_paired_win_rates_bayesian(3, 1, 2, seed=0)
        assert r.outcomes.num_wins == 3
        assert r.outcomes.num_ties == 1
        assert r.outcomes.num_losses == 2

    def test_keyword_counts(self):
        r = compare_paired_win_rates_bayesian(wins=3, ties=1, losses=2, seed=0)
        assert r.outcomes.num_wins == 3
        assert r.outcomes.num_ties == 1
        assert r.outcomes.num_losses == 2

    def test_seed_is_keyword_only(self):
        with pytest.raises(TypeError):
            compare_paired_win_rates_bayesian(3, 1, 2, 0)  # type: ignore

    def test_seed_is_required(self):
        with pytest.raises(TypeError):
            compare_paired_win_rates_bayesian(3, 1, 2)  # type: ignore


# ---------------------------------------------------------------------------
# Outcomes are stored as given
# ---------------------------------------------------------------------------

class TestOutcomes:
    def test_outcomes_type(self, mixed):
        assert isinstance(mixed.outcomes, ComparisonOutcomes)

    @pytest.mark.parametrize("wins, ties, losses", [
        (3, 1, 2),
        (0, 5, 0),
        (10, 0, 7),
        (2.5, 1.0, 0.5),
    ])
    def test_outcomes_match_inputs(self, wins, ties, losses):
        r = run(wins, ties, losses)
        assert r.outcomes.num_wins == wins
        assert r.outcomes.num_ties == ties
        assert r.outcomes.num_losses == losses
        assert r.outcomes.num_results == pytest.approx(wins + ties + losses)


# ---------------------------------------------------------------------------
# Input types: ints, floats and numpy scalars give the same result
# ---------------------------------------------------------------------------

class TestInputTypes:
    @pytest.mark.parametrize("cast", [int, float, np.int64, np.float64])
    def test_types_give_identical_estimates(self, cast):
        ref = run(5, 2, 3, seed=3)
        r = run(cast(5), cast(2), cast(3), seed=3)
        assert r.prob_win_median == pytest.approx(ref.prob_win_median)
        assert r.nb_median == pytest.approx(ref.nb_median)
        assert r.test_statistic_median == pytest.approx(ref.test_statistic_median)
        assert r.p_direction == pytest.approx(ref.p_direction)

    def test_fractional_counts(self):
        r = run(2.5, 1.0, 1.5)
        assert isinstance(r, BayesianComparisonResult)
        assert r.prob_win_hdi.lower <= r.prob_win_median <= r.prob_win_hdi.upper


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

class TestReproducibility:
    def test_same_seed_same_result(self):
        r1 = run(2, 1, 2, seed=7)
        r2 = run(2, 1, 2, seed=7)
        assert r1.prob_win_median == r2.prob_win_median
        assert r1.nb_median == r2.nb_median
        assert r1.p_direction == r2.p_direction

    def test_different_seeds_differ(self):
        r1 = run(2, 1, 2, seed=1)
        r2 = run(2, 1, 2, seed=2)
        # With few samples the medians might coincidentally match, but
        # the direction probability (a mean) should differ.
        assert r1.p_direction != r2.p_direction


# ---------------------------------------------------------------------------
# Posterior probabilities sum to one (medians are point estimates of the
# Dirichlet marginals — they need not sum exactly, but should be close)
# ---------------------------------------------------------------------------

class TestProbabilityMassConservation:
    def test_median_probs_approx_sum_to_one(self, mixed):
        total = mixed.prob_win_median + mixed.prob_loss_median + mixed.prob_tie_median
        assert total == pytest.approx(1.0, abs=0.1)

    def test_all_wins_win_median_near_one(self, all_wins):
        assert all_wins.prob_win_median > 0.8

    def test_all_losses_loss_median_near_one(self, all_losses):
        assert all_losses.prob_loss_median > 0.8

    def test_all_ties_tie_median_near_one(self, all_ties):
        assert all_ties.prob_tie_median > 0.8


# ---------------------------------------------------------------------------
# Posterior medians track the observed proportions
# ---------------------------------------------------------------------------

class TestPosteriorTracksData:
    def test_large_counts_median_near_mle(self):
        # With lots of data the prior is negligible
        r = run(6000, 2000, 2000, num_samples=5000)
        assert r.prob_win_median == pytest.approx(0.6, abs=0.01)
        assert r.prob_tie_median == pytest.approx(0.2, abs=0.01)
        assert r.prob_loss_median == pytest.approx(0.2, abs=0.01)
        assert r.nb_median == pytest.approx(0.4, abs=0.02)

    def test_more_counts_gives_narrower_nb_hdi(self):
        small = run(6, 2, 3)
        large = run(60, 20, 30)
        assert (large.nb_hdi.upper - large.nb_hdi.lower) < (small.nb_hdi.upper - small.nb_hdi.lower)


# ---------------------------------------------------------------------------
# HDIs contain the median
# ---------------------------------------------------------------------------

class TestHDIsContainMedian:
    def test_prob_win_hdi(self, mixed):
        assert mixed.prob_win_hdi.lower <= mixed.prob_win_median <= mixed.prob_win_hdi.upper

    def test_prob_loss_hdi(self, mixed):
        assert mixed.prob_loss_hdi.lower <= mixed.prob_loss_median <= mixed.prob_loss_hdi.upper

    def test_prob_tie_hdi(self, mixed):
        assert mixed.prob_tie_hdi.lower <= mixed.prob_tie_median <= mixed.prob_tie_hdi.upper

    def test_wr_hdi(self, mixed):
        assert mixed.wr_hdi.lower <= mixed.wr_median <= mixed.wr_hdi.upper

    def test_wo_hdi(self, mixed):
        assert mixed.wo_hdi.lower <= mixed.wo_median <= mixed.wo_hdi.upper

    def test_nb_hdi(self, mixed):
        assert mixed.nb_hdi.lower <= mixed.nb_median <= mixed.nb_hdi.upper

    def test_test_statistic_hdi(self, mixed):
        assert mixed.test_statistic_hdi.lower <= mixed.test_statistic_median <= mixed.test_statistic_hdi.upper


# ---------------------------------------------------------------------------
# HDIs are ordered (lower < upper)
# ---------------------------------------------------------------------------

class TestHDIOrdering:
    @pytest.mark.parametrize("attr", [
        "prob_win_hdi", "prob_loss_hdi", "prob_tie_hdi",
        "wr_hdi", "wo_hdi", "nb_hdi", "test_statistic_hdi",
    ])
    def test_hdi_lower_lt_upper(self, mixed, attr):
        hdi = getattr(mixed, attr)
        assert hdi.lower < hdi.upper


# ---------------------------------------------------------------------------
# Probability values are in valid ranges
# ---------------------------------------------------------------------------

class TestValueRanges:
    def test_p_direction_in_unit_interval(self, mixed):
        assert 0.0 <= mixed.p_direction <= 1.0

    def test_p_sig_neg_in_unit_interval(self, mixed):
        assert 0.0 <= mixed.p_sig_neg <= 1.0

    def test_p_sig_pos_in_unit_interval(self, mixed):
        assert 0.0 <= mixed.p_sig_pos <= 1.0

    def test_p_sig_bidirectional_in_unit_interval(self, mixed):
        assert 0.0 <= mixed.p_sig_bidirectional <= 1.0

    def test_p_sig_bidirectional_equals_neg_plus_pos(self, mixed):
        assert mixed.p_sig_bidirectional == pytest.approx(
            mixed.p_sig_neg + mixed.p_sig_pos, abs=1e-6
        )

    def test_prob_medians_in_unit_interval(self, mixed):
        assert 0.0 <= mixed.prob_win_median <= 1.0
        assert 0.0 <= mixed.prob_loss_median <= 1.0
        assert 0.0 <= mixed.prob_tie_median <= 1.0


# ---------------------------------------------------------------------------
# Symmetry: swapping wins and losses flips win/loss quantities
# ---------------------------------------------------------------------------

class TestSymmetry:
    @pytest.mark.parametrize("wins, ties, losses", [
        (3, 1, 1),
        (5, 0, 2),
        (12, 4, 1),
        (5, 0, 5),
    ])
    def test_swap_flips_prob_win_and_loss_medians(self, wins, ties, losses):
        fwd = run(wins, ties, losses, seed=0)
        rev = run(losses, ties, wins, seed=0)
        assert fwd.prob_win_median == pytest.approx(rev.prob_loss_median, abs=0.05)
        assert fwd.prob_loss_median == pytest.approx(rev.prob_win_median, abs=0.05)
        assert fwd.prob_tie_median == pytest.approx(rev.prob_tie_median, abs=0.05)

    @pytest.mark.parametrize("wins, ties, losses", [
        (3, 1, 1),
        (5, 0, 2),
        (12, 4, 1),
    ])
    def test_swap_negates_nb_median(self, wins, ties, losses):
        fwd = run(wins, ties, losses, seed=0)
        rev = run(losses, ties, wins, seed=0)
        assert fwd.nb_median == pytest.approx(-rev.nb_median, abs=0.05)

    @pytest.mark.parametrize("wins, ties, losses", [
        (3, 1, 1),
        (5, 0, 2),
        (12, 4, 1),
    ])
    def test_swap_complements_p_direction(self, wins, ties, losses):
        fwd = run(wins, ties, losses, seed=0)
        rev = run(losses, ties, wins, seed=0)
        assert fwd.p_direction == pytest.approx(1 - rev.p_direction, abs=0.05)


# ---------------------------------------------------------------------------
# Direction probability tracks the data
# ---------------------------------------------------------------------------

class TestDirectionProbability:
    def test_all_wins_p_direction_near_one(self, all_wins):
        assert all_wins.p_direction > 0.9

    def test_all_losses_p_direction_near_zero(self, all_losses):
        assert all_losses.p_direction < 0.1

    def test_all_ties_p_direction_near_half(self, all_ties):
        assert 0.3 <= all_ties.p_direction <= 0.7


# ---------------------------------------------------------------------------
# Confidence level: higher level → wider HDIs
# ---------------------------------------------------------------------------

class TestConfidenceLevel:
    def test_higher_confidence_gives_wider_nb_hdi(self):
        r90 = run(5, 1, 1, seed=0, confidence_level=0.90)
        r99 = run(5, 1, 1, seed=0, confidence_level=0.99)
        width_90 = r90.nb_hdi.upper - r90.nb_hdi.lower
        width_99 = r99.nb_hdi.upper - r99.nb_hdi.lower
        assert width_99 > width_90


# ---------------------------------------------------------------------------
# Prior strategies
# ---------------------------------------------------------------------------

class TestPriorStrategies:
    @pytest.mark.parametrize("strategy", [
        "ones", "bayes-laplace", "jeffreys", "haldane",
        0.5, 2.0,
        [0.5, 1.0, 1.5],
    ])
    def test_named_and_numeric_strategies_run(self, strategy):
        r = run(2, 1, 2, prior_strategy=strategy)
        assert isinstance(r, BayesianComparisonResult)

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError):
            run(1, 0, 2, prior_strategy="flat")

    def test_negative_scalar_prior_raises(self):
        with pytest.raises(ValueError):
            run(1, 0, 2, prior_strategy=-1.0)

    def test_wrong_length_array_prior_raises(self):
        with pytest.raises(ValueError):
            run(1, 0, 2, prior_strategy=[1.0, 1.0])


# ---------------------------------------------------------------------------
# num_samples propagates correctly
# ---------------------------------------------------------------------------

class TestNumSamples:
    @pytest.mark.parametrize("num_samples", [100, 1000, 5000])
    def test_various_num_samples_run(self, num_samples):
        r = run(2, 0, 2, seed=0, num_samples=num_samples)
        assert isinstance(r, BayesianComparisonResult)

    def test_more_samples_reduces_variance_of_median(self):
        medians_low  = [run(12, 0, 8, seed=s, num_samples=200).nb_median  for s in range(20)]
        medians_high = [run(12, 0, 8, seed=s, num_samples=5000).nb_median for s in range(20)]
        assert np.std(medians_high) < np.std(medians_low)
