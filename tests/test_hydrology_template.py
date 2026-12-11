"""Regression tests for the hydrology configuration template."""

import re

from meshflow.utility.templating import environment, TEMPLATE_HYDROLOGY


def test_routing_comments_have_a_space_after_five_classes():
    """Routing values must never merge with the trailing comment.

    This reproduces the Nepal case with five river classes, where the
    routing values extend past the comment column and previously produced
    values such as ``1.000E-05# comment for line``.
    """
    routing_dict = [
        {
            "r2n": 0.4,
            "r1n": 0.02,
            "pwr": 2.5,
            "flz": 1e-5,
        }
        for _ in range(5)
    ]

    text = environment.get_template(TEMPLATE_HYDROLOGY).render(
        routing_dict=routing_dict,
        gru_dict=[],
        routing=["R2N", "R1N", "PWR", "FLZ"],
        hydrology=[],
    )

    routing_lines = [
        line for line in text.splitlines()
        if re.match(r"^\s*(R2N|R1N|PWR|FLZ)\b", line)
    ]

    assert len(routing_lines) == 4
    for line in routing_lines:
        assert re.search(r"\s#", line), (
            f"Missing space before the comment: {line!r}"
        )
