# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for extra Dynamo-specific metrics."""

import pytest

from aiperf.common.enums import SSEFieldType
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import (
    ParsedResponse,
    ParsedResponseRecord,
    RequestRecord,
)
from aiperf.common.models.record_models import (
    SSEField,
    SSEMessage,
    TextResponseData,
    TokenCounts,
)
from aiperf.metrics.metric_dicts import MetricRecordDict
from aiperf.metrics.types.extra_dynamo_metrics import BypassedPrefillMetric


def _data_msg(text: str) -> SSEMessage:
    return SSEMessage(perf_ns=150, packets=[SSEField(name="data", value=f'{{"text":"{text}"}}')])


def _bypass_msg() -> SSEMessage:
    # Mirrors Annotated::from_annotation("x-bypass-remote-prefill", &true): event + comment.
    return SSEMessage(
        perf_ns=150,
        packets=[
            SSEField(name="event", value="x-bypass-remote-prefill"),
            SSEField(name=SSEFieldType.COMMENT, value="true"),
        ],
    )


def _record(responses) -> ParsedResponseRecord:
    request = RequestRecord(
        start_perf_ns=100, timestamp_ns=100, end_perf_ns=150, responses=responses
    )
    return ParsedResponseRecord(
        request=request,
        responses=[ParsedResponse(perf_ns=150, data=TextResponseData(text="x"))],
        token_counts=TokenCounts(input=10, output=1, reasoning=None),
    )


def test_bypassed_when_event_present():
    m = BypassedPrefillMetric()
    record = _record([_bypass_msg(), _data_msg("Hello"), _data_msg(" world")])
    assert m.parse_record(record, MetricRecordDict()) == 1


def test_not_bypassed_when_event_absent():
    m = BypassedPrefillMetric()
    record = _record([_data_msg("Hello"), _data_msg(" world")])
    assert m.parse_record(record, MetricRecordDict()) == 0


def test_no_sse_responses_yields_no_value():
    m = BypassedPrefillMetric()
    with pytest.raises(NoMetricValue):
        m.parse_record(_record([]), MetricRecordDict())


def test_metric_is_registered():
    from aiperf.metrics import MetricRegistry

    assert MetricRegistry.get_class("bypassed_prefill") is BypassedPrefillMetric
