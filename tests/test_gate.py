"""The published self-tests of voice_gate_v3/v4/v5, run against the merged port."""

import pytest

from kestrel.gate import gate, spark_faithful

BAD = [
    # v3
    (
        "The Context window is the prompt is the code is the wiki is the training set",
        "Context and training set.",
    ),
    (
        "You can route claude, codex, gemini, grok, fine tuned lores etc.",
        "Route Claude, Codex, Gemini, Grok, and fine-tuned LoRAs.",
    ),
    (
        "It runs 1000 times faster than a frontier model and better than SOTA.",
        "Runs faster than a frontier model at close to $0.",
    ),
    (
        "One team of 10 high agency people can outship 60 people 5x.",
        "A team of 8 to 12 people outships 60 people.",
    ),
    (
        "Then wait 3 months to give your AI an environment.",
        "Teams stall for months before giving agents an environment.",
    ),
    ("Read the full post at https://paulgraham.com/jessica.html", "Short note about founder hiring."),
    ("people want you to believe that @[agent] is amazing", "Talk about coding agents."),
    ("Here is the entire system step by step:", "Explain the 4 steps."),
    ("Not because they work harder. Because they wait less.", "Small teams wait less."),
    ("The fix isn't more seats. It's a shared agent harness.", "Use a shared agent harness."),
    ("This is great #AI", "Great AI."),
    # v4
    (
        "The #1 reason multi-agent demos fail in production is that you built 12 specialized agents before you "
        "built a deterministic verifier.\n\nA single agent + clear unit tests, screenshots, or real outcomes beats "
        "a swarm of agents with no way to check its work.",
        "multi-agent demos fail because people build 12 agents before one basic test",
    ),
    (
        "What if you could get scoped permissions, injected secrets, and customer-owned cloud storage on day 1?",
        "give agents scoped permissions on day 1",
    ),
    (
        "Here's how teams are keeping their internal docs accurate so their AI agents actually stay useful:\n1. capture\n2. git",
        "how teams keep docs accurate for agents",
    ),
    (
        "The highest-bookmark launch posts all have one thing in common: real numbers.",
        "best launch posts show real numbers",
    ),
    # v5
    (
        "Why? Because every workflow dies in a tab. Put marketing, ops, etc. with shared files, etc.",
        "50 seats only 3 build workflows",
    ),
    ("After shipping a system, here's how to do it:\n1. git\n2. rules", "keep internal docs fresh"),
    ("Fix: put marketing and ops in one harness.", "shared agent harness"),
    (
        "One agent that can verify its own work > a swarm of multi-agents.",
        "1 agent with test vs 12-agent swarm",
    ),
    ("Small model + your own data is still underrated.", "3.4B model trained on 45 screenshots"),
    ("That's it. That's the whole playbook.", "technical launch posts"),
    ("Swapping models is a config change, not a migration.", "multi-model orchestration"),
]

GOOD = [
    (
        "The #1 model on a general leaderboard can still lose on your actual traffic.\n\n"
        "Build a 50-example eval from your own real production edge cases and past corrections. In 10 minutes you "
        "will learn more than from any public benchmark.",
        "Public leaderboard #1 model vs 50-example eval from real production edge cases and past corrections in 10 minutes.",
    ),
    (
        "4 ways teams keep internal docs accurate for agents:\n\n1. Capture updates inside daily work\n"
        "2. Store plain markdown in git with role permissions\n3. Turn repeated corrections into durable rules\n"
        "4. Run automated nightly staleness checks",
        "4 steps: 1) capture updates in daily work, 2) plain markdown in git with role permissions, 3) repeated "
        "corrections into rules, 4) nightly staleness checks.",
    ),
    (
        "half the multi-agent demos i see are 12 agents talking to each other with zero tests. one agent that can "
        "actually run a check beats all of them",
        "multi-agent demos fail because people build 12 agents before one basic test",
    ),
    (
        "people keep building 12-agent swarms before they even have a test that tells one agent if it messed up",
        "12-agent swarms without a basic test",
    ),
    (
        "this is the most insane advice i've ever heard\n\ni can build a 50 question eval from my own real bugs in 10 minutes",
        "50 example eval in 10 min vs leaderboards",
    ),
]


@pytest.mark.parametrize(("text", "prompt"), BAD)
def test_catches_ai_tells(text: str, prompt: str) -> None:
    r = gate(text, prompt)
    assert r.score == 0.0, r.violations


@pytest.mark.parametrize(("text", "prompt"), GOOD)
def test_passes_human_tweets(text: str, prompt: str) -> None:
    r = gate(text, prompt)
    assert r.clean, r.violations


def test_quote_text_counts_as_grounding() -> None:
    draft = "26B params and it runs on a laptop. local agents just got real"
    assert not gate(draft, "Spark: local agents on a laptop").clean  # 26B invented
    prompt = 'Quote-tweeting:\n"Inkling 2 Mini is a looped transformer with just 26B parameters"\n\nSpark: local agents on a laptop'
    assert gate(draft, prompt).clean


def test_spark_faithfulness() -> None:
    spark = "shipped offline mode, sync conflicts were the hard part, took longer than the whole app"
    assert spark_faithful(
        spark, "offline mode is out. the sync conflicts took longer than building the rest of the app"
    )
    assert not spark_faithful(spark, "nice weather today, going for a walk by the river with the dog later")
