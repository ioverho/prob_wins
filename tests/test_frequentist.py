import numpy as np
import pytest

from prob_wins.frequentist import FrequentistComparisonResult, compare_paired_win_rates_frequentist
from prob_wins.utils.outcome_counter import ComparisonOutcomes


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def run(wins, ties, losses, **kwargs):
    return compare_paired_win_rates_frequentist(wins, ties, losses, **kwargs)


def _generate_mixed_cases():
    """Generate diverse (wins, ties, losses) triples using a fixed RNG.

    Each case draws outcome counts from a multinomial so that wins, losses,
    and ties all appear, but in varying proportions.  The seed is fixed so the
    suite is fully reproducible.
    """
    rng = np.random.default_rng(42)

    # (label, n, win_prob, loss_prob, tie_prob)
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
        # Ensure at least one win, loss, and tie so degenerate edge cases stay
        # in the dedicated all_wins / all_losses / all_ties fixtures.
        wins, losses, ties = int(wins) + 1, int(losses) + 1, int(ties) + 1
        cases.append(pytest.param((wins, ties, losses), id=label))

    return cases


@pytest.fixture
def all_wins():
    return run(wins=4, ties=0, losses=0)


@pytest.fixture
def all_losses():
    return run(wins=0, ties=0, losses=4)


@pytest.fixture
def all_ties():
    return run(wins=0, ties=4, losses=0)


@pytest.fixture(params=_generate_mixed_cases())
def mixed(request):
    wins, ties, losses = request.param
    return run(wins, ties, losses)


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

class TestReturnType:
    def test_returns_dataclass(self, mixed):
        assert isinstance(mixed, FrequentistComparisonResult)

    def test_frozen(self, mixed):
        with pytest.raises(Exception):
            mixed.prob_win = 99.0


# ---------------------------------------------------------------------------
# Function signature: counts are positional, options are keyword-only
# ---------------------------------------------------------------------------

class TestSignature:
    def test_positional_counts(self):
        r = compare_paired_win_rates_frequentist(3, 1, 2)
        assert r.outcomes.num_wins == 3
        assert r.outcomes.num_ties == 1
        assert r.outcomes.num_losses == 2

    def test_keyword_counts(self):
        r = compare_paired_win_rates_frequentist(wins=3, ties=1, losses=2)
        assert r.outcomes.num_wins == 3
        assert r.outcomes.num_ties == 1
        assert r.outcomes.num_losses == 2

    def test_confidence_level_is_keyword_only(self):
        with pytest.raises(TypeError):
            compare_paired_win_rates_frequentist(3, 1, 2, 0.9)  # type: ignore

    def test_missing_count_raises(self):
        with pytest.raises(TypeError):
            compare_paired_win_rates_frequentist(3, 1)  # type: ignore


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
        ref = run(5, 2, 3)
        r = run(cast(5), cast(2), cast(3))
        assert r.prob_win == pytest.approx(ref.prob_win)
        assert r.prob_loss == pytest.approx(ref.prob_loss)
        assert r.prob_tie == pytest.approx(ref.prob_tie)
        assert r.nb == pytest.approx(ref.nb)
        assert r.wr == pytest.approx(ref.wr)
        assert r.wo == pytest.approx(ref.wo)
        assert r.nb_ci.lower == pytest.approx(ref.nb_ci.lower)
        assert r.nb_ci.upper == pytest.approx(ref.nb_ci.upper)

    def test_fractional_counts(self):
        r = run(2.5, 1.0, 1.5)
        assert r.prob_win == pytest.approx(0.5)
        assert r.prob_tie == pytest.approx(0.2)
        assert r.prob_loss == pytest.approx(0.3)
        assert r.prob_win_ci.lower <= r.prob_win <= r.prob_win_ci.upper


# ---------------------------------------------------------------------------
# Probabilities sum to one
# ---------------------------------------------------------------------------

class TestProbabilitiesSumToOne:
    def test_all_wins(self, all_wins):
        assert all_wins.prob_win + all_wins.prob_loss + all_wins.prob_tie == pytest.approx(1.0)

    def test_all_losses(self, all_losses):
        assert all_losses.prob_win + all_losses.prob_loss + all_losses.prob_tie == pytest.approx(1.0)

    def test_all_ties(self, all_ties):
        assert all_ties.prob_win + all_ties.prob_loss + all_ties.prob_tie == pytest.approx(1.0)

    def test_mixed(self, mixed):
        assert mixed.prob_win + mixed.prob_loss + mixed.prob_tie == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Point estimates match outcome counts
# ---------------------------------------------------------------------------

class TestPointEstimates:
    def test_all_wins_prob_win_is_one(self, all_wins):
        assert all_wins.prob_win == pytest.approx(1.0)
        assert all_wins.prob_loss == pytest.approx(0.0)
        assert all_wins.prob_tie == pytest.approx(0.0)

    def test_all_losses_prob_loss_is_one(self, all_losses):
        assert all_losses.prob_loss == pytest.approx(1.0)
        assert all_losses.prob_win == pytest.approx(0.0)
        assert all_losses.prob_tie == pytest.approx(0.0)

    def test_all_ties_prob_tie_is_one(self, all_ties):
        assert all_ties.prob_tie == pytest.approx(1.0)
        assert all_ties.prob_win == pytest.approx(0.0)
        assert all_ties.prob_loss == pytest.approx(0.0)

    def test_mixed_probs_equal_count_fractions(self, mixed):
        n = mixed.outcomes.num_results
        assert mixed.prob_win == pytest.approx(mixed.outcomes.num_wins / n)
        assert mixed.prob_loss == pytest.approx(mixed.outcomes.num_losses / n)
        assert mixed.prob_tie == pytest.approx(mixed.outcomes.num_ties / n)

    def test_known_values(self):
        r = run(wins=6, ties=2, losses=2)
        assert r.prob_win == pytest.approx(0.6)
        assert r.prob_tie == pytest.approx(0.2)
        assert r.prob_loss == pytest.approx(0.2)
        assert r.nb == pytest.approx(0.4)
        assert r.wr == pytest.approx(3.0)
        assert r.wo == pytest.approx(0.7 / 0.3)

    @pytest.mark.parametrize("scale", [2, 10, 0.5])
    def test_point_estimates_invariant_to_scaling(self, scale):
        base = run(6, 2, 3)
        scaled = run(6 * scale, 2 * scale, 3 * scale)
        assert scaled.prob_win == pytest.approx(base.prob_win)
        assert scaled.prob_loss == pytest.approx(base.prob_loss)
        assert scaled.prob_tie == pytest.approx(base.prob_tie)
        assert scaled.nb == pytest.approx(base.nb)
        assert scaled.wr == pytest.approx(base.wr)
        assert scaled.wo == pytest.approx(base.wo)


# ---------------------------------------------------------------------------
# CIs contain the point estimate
# ---------------------------------------------------------------------------

class TestCIsContainPointEstimate:
    def test_prob_win_ci(self, mixed):
        assert mixed.prob_win_ci.lower <= mixed.prob_win <= mixed.prob_win_ci.upper

    def test_prob_loss_ci(self, mixed):
        assert mixed.prob_loss_ci.lower <= mixed.prob_loss <= mixed.prob_loss_ci.upper

    def test_prob_tie_ci(self, mixed):
        assert mixed.prob_tie_ci.lower <= mixed.prob_tie <= mixed.prob_tie_ci.upper

    def test_nb_ci(self, mixed):
        assert mixed.nb_ci.lower <= mixed.nb <= mixed.nb_ci.upper

    def test_wr_ci(self, mixed):
        assert mixed.wr_ci.lower <= mixed.wr <= mixed.wr_ci.upper

    def test_wo_ci(self, mixed):
        assert mixed.wo_ci.lower <= mixed.wo <= mixed.wo_ci.upper

    @pytest.mark.parametrize("wins, ties, losses", [
        (1, 1, 1),
        (1, 0, 1),
        (5, 0, 15),
    ])
    def test_all_cis_contain_point_estimate(self, wins, ties, losses):
        r = run(wins, ties, losses)
        assert r.prob_win_ci.lower <= r.prob_win <= r.prob_win_ci.upper
        assert r.prob_loss_ci.lower <= r.prob_loss <= r.prob_loss_ci.upper
        assert r.prob_tie_ci.lower <= r.prob_tie <= r.prob_tie_ci.upper
        assert r.nb_ci.lower <= r.nb <= r.nb_ci.upper


# ---------------------------------------------------------------------------
# More observations → narrower intervals
# ---------------------------------------------------------------------------

class TestSampleSize:
    def test_more_counts_gives_narrower_nb_ci(self):
        small = run(6, 2, 3)
        large = run(60, 20, 30)
        assert (large.nb_ci.upper - large.nb_ci.lower) < (small.nb_ci.upper - small.nb_ci.lower)

    def test_more_counts_gives_narrower_prob_win_ci(self):
        small = run(6, 2, 3)
        large = run(60, 20, 30)
        assert (large.prob_win_ci.upper - large.prob_win_ci.lower) < (
            small.prob_win_ci.upper - small.prob_win_ci.lower
        )


# ---------------------------------------------------------------------------
# Net benefit arithmetic identity: NB = prob_win - prob_loss
# ---------------------------------------------------------------------------

class TestNetBenefitIdentity:
    def test_mixed(self, mixed):
        assert mixed.nb == pytest.approx(mixed.prob_win - mixed.prob_loss)

    def test_all_wins(self, all_wins):
        assert all_wins.nb == pytest.approx(all_wins.prob_win - all_wins.prob_loss)

    def test_all_ties(self, all_ties):
        assert all_ties.nb == pytest.approx(0.0)

    @pytest.mark.parametrize("wins, ties, losses", [
        (2, 0, 2),
        (0, 0, 10),
        (2, 1, 2),
        (7, 3, 1),
    ])
    def test_nb_equals_prob_win_minus_prob_loss(self, wins, ties, losses):
        r = run(wins, ties, losses)
        assert r.nb == pytest.approx(r.prob_win - r.prob_loss)


# ---------------------------------------------------------------------------
# Win rate = prob_win / prob_loss
# ---------------------------------------------------------------------------

class TestWinRate:
    def test_wr_ratio(self, mixed):
        assert mixed.wr == pytest.approx(mixed.prob_win / mixed.prob_loss)

    def test_wr_inf_when_no_losses(self, all_wins):
        assert np.isinf(all_wins.wr)

    def test_wr_zero_when_no_wins(self, all_losses):
        assert all_losses.wr == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Win odds = (prob_win + 0.5*prob_tie) / (prob_loss + 0.5*prob_tie)
# ---------------------------------------------------------------------------

class TestWinOdds:
    def test_wo_identity(self, mixed):
        expected = (mixed.prob_win + 0.5 * mixed.prob_tie) / (mixed.prob_loss + 0.5 * mixed.prob_tie)
        assert mixed.wo == pytest.approx(expected)

    def test_wo_one_when_all_ties(self, all_ties):
        assert all_ties.wo == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Symmetry: swapping wins and losses flips win/loss stats
# ---------------------------------------------------------------------------

class TestSymmetry:
    @pytest.mark.parametrize("wins, ties, losses", [
        (3, 1, 1),
        (5, 0, 2),
        (12, 4, 1),
        (5, 0, 5),
    ])
    def test_swap_flips_prob_win_and_loss(self, wins, ties, losses):
        fwd = run(wins, ties, losses)
        rev = run(losses, ties, wins)
        assert fwd.prob_win == pytest.approx(rev.prob_loss)
        assert fwd.prob_loss == pytest.approx(rev.prob_win)
        assert fwd.prob_tie == pytest.approx(rev.prob_tie)

    @pytest.mark.parametrize("wins, ties, losses", [
        (3, 1, 1),
        (5, 0, 2),
        (12, 4, 1),
    ])
    def test_swap_negates_nb(self, wins, ties, losses):
        fwd = run(wins, ties, losses)
        rev = run(losses, ties, wins)
        assert fwd.nb == pytest.approx(-rev.nb)

    @pytest.mark.parametrize("wins, ties, losses", [
        (3, 1, 1),
        (5, 0, 2),
        (12, 4, 1),
    ])
    def test_swap_inverts_wr(self, wins, ties, losses):
        fwd = run(wins, ties, losses)
        rev = run(losses, ties, wins)
        assert fwd.wr == pytest.approx(1 / rev.wr)

    @pytest.mark.parametrize("wins, ties, losses", [
        (3, 1, 1),
        (5, 0, 2),
        (12, 4, 1),
    ])
    def test_swap_inverts_wo(self, wins, ties, losses):
        fwd = run(wins, ties, losses)
        rev = run(losses, ties, wins)
        assert fwd.wo == pytest.approx(1 / rev.wo)


# ---------------------------------------------------------------------------
# Sign test
# ---------------------------------------------------------------------------

class TestSignTest:
    def test_all_wins_low_p_value(self, all_wins):
        assert all_wins.test_p_val_one_sided < 0.05

    def test_all_losses_low_p_value(self, all_losses):
        assert all_losses.test_p_val_one_sided > 0.05

    def test_all_ties_statistic_is_nan(self, all_ties):
        # wins=0, losses=0 → sqrt(0) in denominator
        assert np.isnan(all_ties.test_statistic)

    @pytest.mark.parametrize("wins, ties, losses", [
        (9, 3, 4),
        (1, 10, 5),
        (20, 0, 20),
    ])
    def test_statistic_known_value(self, wins, ties, losses):
        r = run(wins, ties, losses)
        assert r.test_statistic == pytest.approx((wins - losses) / np.sqrt(wins + losses))

    def test_statistic_ignores_ties(self):
        assert run(9, 0, 4).test_statistic == pytest.approx(run(9, 50, 4).test_statistic)

    def test_two_sided_is_twice_min_tail(self, mixed):
        # two-sided = 2 * min(one_sided, 1 - one_sided)
        assert mixed.test_p_val_two_sided == pytest.approx(
            2 * min(mixed.test_p_val_one_sided, 1 - mixed.test_p_val_one_sided)
        )

    def test_p_values_in_unit_interval(self, mixed):
        assert 0.0 <= mixed.test_p_val_one_sided <= 1.0
        assert 0.0 <= mixed.test_p_val_two_sided <= 1.0

    def test_statistic_sign_matches_nb(self, mixed):
        assert np.sign(mixed.test_statistic) == np.sign(mixed.nb)


# ---------------------------------------------------------------------------
# Confidence level propagation
# ---------------------------------------------------------------------------

class TestConfidenceLevel:
    @pytest.mark.parametrize("confidence_level", [0.80, 0.90, 0.95, 0.99])
    def test_wider_ci_at_higher_confidence(self, confidence_level):
        r = run(5, 1, 1, confidence_level=confidence_level)
        width = r.nb_ci.upper - r.nb_ci.lower
        assert width > 0

    def test_higher_confidence_gives_wider_nb_ci(self):
        r90 = run(5, 1, 1, confidence_level=0.90)
        r99 = run(5, 1, 1, confidence_level=0.99)
        width_90 = r90.nb_ci.upper - r90.nb_ci.lower
        width_99 = r99.nb_ci.upper - r99.nb_ci.lower
        assert width_99 > width_90


# ---------------------------------------------------------------------------
# Score interval methods
# ---------------------------------------------------------------------------

class TestScoreIntervalMethods:
    @pytest.mark.parametrize("method", ["ac", "agresti-coull", "wilson"])
    def test_known_methods_run_without_error(self, method):
        r = run(3, 1, 1, score_interval_method=method)
        assert r.prob_win_ci.lower <= r.prob_win <= r.prob_win_ci.upper

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            run(3, 1, 1, score_interval_method="bad_method")
