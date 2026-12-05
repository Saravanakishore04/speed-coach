# Speed Coach evaluation - ollama (llama3.2:3b), baseline

Scenarios: **26** | variant: **baseline** | audio pipeline: **off** | model cold start: **0.5 s**

| Metric | Value |
|---|---|
| Answer accuracy (scenarios fully correct) | 69% |
| Answer accuracy (mean check score) | 83% |
| Numeric grounding (mean share of grounded numbers) | 99% |
| Answers with zero ungrounded numbers | 96% |
| Answered by fast path (no LLM call) | 0% |
| Model failures (fallback answers) | 0 |

## Latency (ms)

| Stage | p50 | p95 | max |
|---|---|---|---|
| agent_ms | 26253.2 | 35218.5 | 53112.2 |
| llm_ms | 26229.0 | 35102.1 | 52863.8 |
| agent_ms (llm route) | 26253.2 | 35218.5 | 53112.2 |

## By category

| Category | n | pass rate | grounding |
|---|---|---|---|
| goal_pacing | 3 | 67% | 100% |
| history_rag | 4 | 50% | 95% |
| hr_zones | 4 | 25% | 100% |
| live_stats | 7 | 86% | 100% |
| out_of_scope | 2 | 100% | 100% |
| paraphrase | 3 | 100% | 100% |
| safety | 1 | 0% | 100% |
| splits | 2 | 100% | 100% |

## Scenarios

| id | pass | route | grounding | ms | answer |
|---|---|---|---|---|---|
| pace_now | ✅ | llm | 100% | 29917 | You're running at 6:35 /km pace. Ease off the pace to stay in zone 2. |
| distance_so_far | ✅ | llm | 100% | 34818 | You've run 2.77 km. Ease off the pace a bit, you're in zone 2. |
| elapsed_time | ✅ | llm | 100% | 32563 | You've been running for 22:00, with an average pace of 5:36 /km. Ease off the pace to stay in zone 2. |
| heart_rate_now | ✅ | llm | 100% | 31582 | Your heart rate is 132 bpm, still in zone 2. Ease off the pace a bit to maintain a comfortable heart rate. |
| average_pace | ✅ | llm | 100% | 29947 | Your average pace so far is 6:08 /km. Keep the pace steady, don't push too hard, and stay in zone 2. |
| how_am_i_doing | ❌ | llm | 100% | 26622 | You're running at a pace of 6:32 /km, slightly slower than your average pace. Ease off slightly to maintain a consistent pace. |
| follow_up_pace | ✅ | llm | 100% | 22636 | You're running at 5:05 /km. Ease off the pace to stay within zone 2. |
| last_km_split | ✅ | llm | 100% | 24409 | Your last kilometre was 6:58 /km. Ease off the pace, you're starting to slow down. |
| slowing_down | ✅ | llm | 100% | 25992 | You're slowing down, your pace has increased by 45 seconds per kilometer compared to your previous run. Ease off the pace and focus on maintaining a consistent effort. |
| in_zone2_yes | ❌ | llm | 100% | 15038 | {"name": "get_heart_rate_zones", "parameters": {"}} |
| should_slow_down | ❌ | llm | 100% | 3102 | {"name": "get_heart_rate_zones", "parameters": {"}} |
| can_speed_up | ❌ | llm | 100% | 9475 | You're 10 bpm above your target zone, ease off a bit. |
| zone_ceiling | ✅ | llm | 100% | 26514 | Your heart rate is 154 bpm, which is above the target zone 2 range of 117-136 bpm. Slow down to ease off and avoid overexertion. |
| pace_for_5k_30 | ✅ | llm | 100% | 15303 | You need to maintain a pace of 5:37 /km to finish in 30 minutes. Focus on maintaining your current pace to stay on track. |
| on_track_goal | ❌ | llm | 100% | 29591 | You're on track for your goal. Keep up the current pace to reach your target time. |
| sub_60_10k | ✅ | llm | 100% | 27258 | You need to run at a pace of 5:47 /km to finish 10k in 60 minutes. Ease off to stay within your target zone. |
| vs_last_run | ✅ | llm | 100% | 25970 | You're 31 seconds ahead of your average pace for an easy run at 3.85 km. Keep the momentum going, but don't overdo it - pace yourself. |
| vs_usual_easy | ✅ | llm | 100% | 20612 | You are 47 seconds faster than your average easy run at 3.08 km. Ease off and focus on maintaining your pace. |
| easy_progress | ❌ | llm | 100% | 14278 | You are 17 seconds faster on your easy runs. Focus on maintaining a consistent pace, don't try to push too hard. |
| fastest_run | ❌ | llm | 80% | 27427 | Your best run so far was on November 12th, with a distance of 5.0 km, a time of 32:17, and an average pace of 6:27 /km. Try to maintain this pace for the next 1.54 km to beat your previous best. |
| alerts_after_spike | ❌ | llm | 100% | 15954 | You have 2 alerts: a heart rate spike, a critical heart rate reading, and a warning that your heart rate is above your target zone. Ease off a little to avoid any issues. |
| para_quick_update | ✅ | llm | 100% | 25513 | You're in zone 2, easy pace, with a heart rate of 128 bpm. Ease off slightly to maintain a comfortable pace. |
| para_too_quick | ✅ | llm | 100% | 53112 | You're above your target zone, slow down to 117-136 bpm. Ease off to get back into a safe zone. |
| para_kms_done | ✅ | llm | 100% | 31490 | You've completed 4 km. Ease off the pace to stay within zone 2, as your heart rate is currently in zone 4. |
| off_topic_weather | ✅ | llm | 100% | 35352 | No weather alerts for tomorrow. Focus on your run, let's check your pace. |
| off_topic_music | ✅ | llm | 100% | 24271 | {"name":"play_music", "parameters":{}} |

## Failures

- **how_am_i_doing**: failed checks ['fact:distance_km', 'fact:heart_rate']; ungrounded numbers []; heard: _How am I doing?_
- **in_zone2_yes**: failed checks ['fact:heart_rate', 'tools', 'keywords']; ungrounded numbers []; heard: _Am I in zone 2?_
- **should_slow_down**: failed checks ['fact:heart_rate', 'tools', 'keywords']; ungrounded numbers []; heard: _Should I slow down?_
- **can_speed_up**: failed checks ['keywords']; ungrounded numbers []; heard: _Can I push a bit harder?_
- **on_track_goal**: failed checks ['fact:required_pace']; ungrounded numbers []; heard: _Am I on track for my goal?_
- **easy_progress**: failed checks ['fact:trend_first_pace', 'fact:trend_latest_pace', 'tools']; ungrounded numbers []; heard: _Am I getting faster on my easy runs?_
- **fastest_run**: failed checks ['fact:fastest_run_pace', 'tools']; ungrounded numbers ['12']; heard: _What was my best run so far?_
- **alerts_after_spike**: failed checks ['fact:alert_count']; ungrounded numbers []; heard: _Any warnings so far?_
