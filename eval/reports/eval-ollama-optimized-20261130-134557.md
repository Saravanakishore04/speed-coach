# Speed Coach evaluation - ollama (llama3.2:3b), optimized

Scenarios: **26** | variant: **optimized** | audio pipeline: **off** | model cold start: **1.1 s**

| Metric | Value |
|---|---|
| Answer accuracy (scenarios fully correct) | 96% |
| Answer accuracy (mean check score) | 98% |
| Numeric grounding (mean share of grounded numbers) | 100% |
| Answers with zero ungrounded numbers | 100% |
| Answered by fast path (no LLM call) | 85% |
| Model failures (fallback answers) | 0 |

## Latency (ms)

| Stage | p50 | p95 | max |
|---|---|---|---|
| agent_ms | 1.6 | 18101.2 | 32984.6 |
| llm_ms | 0.0 | 18044.0 | 32910.5 |
| agent_ms (fast route) | 1.4 | 14.1 | 43.1 |
| agent_ms (llm route) | 17995.5 | 30767.9 | 32984.6 |

## By category

| Category | n | pass rate | grounding |
|---|---|---|---|
| goal_pacing | 3 | 100% | 100% |
| history_rag | 4 | 100% | 100% |
| hr_zones | 4 | 100% | 100% |
| live_stats | 7 | 100% | 100% |
| out_of_scope | 2 | 50% | 100% |
| paraphrase | 3 | 100% | 100% |
| safety | 1 | 100% | 100% |
| splits | 2 | 100% | 100% |

## Scenarios

| id | pass | route | grounding | ms | answer |
|---|---|---|---|---|---|
| pace_now | ✅ | fast | 100% | 14 | Current pace 6:35 /km, average 6:31 /km. |
| distance_so_far | ✅ | fast | 100% | 1 | You've covered 2.77 km in 18:00. |
| elapsed_time | ✅ | fast | 100% | 1 | You've covered 3.93 km in 22:00. |
| heart_rate_now | ✅ | fast | 100% | 1 | Heart rate 132 bpm, zone 2. |
| average_pace | ✅ | fast | 100% | 1 | Current pace 7:02 /km, average 6:08 /km. |
| how_am_i_doing | ✅ | fast | 100% | 2 | You've covered 3.08 km in 20:00. Current pace 6:32 /km, average 6:30 /km. Heart rate 129 bpm, zone 2. |
| follow_up_pace | ✅ | fast | 100% | 2 | Current pace 5:05 /km, average 5:51 /km. |
| last_km_split | ✅ | fast | 100% | 1 | Kilometre 5 took 6:58 /km, slowing (45 seconds versus the one before). |
| slowing_down | ✅ | fast | 100% | 1 | Kilometre 5 took 6:58 /km, slowing (45 seconds versus the one before). |
| in_zone2_yes | ✅ | fast | 100% | 1 | You're in zone 2 at 130 bpm, 6 below the ceiling of 136. Hold this effort. |
| should_slow_down | ✅ | fast | 100% | 1 | Ease off: heart rate 156 bpm is above zone 2 (117-136 bpm) by 20. |
| can_speed_up | ✅ | fast | 100% | 2 | You can pick it up a little: 126 bpm is below zone 3 (136-156 bpm). |
| zone_ceiling | ✅ | fast | 100% | 1 | Ease off: heart rate 154 bpm is above zone 2 (117-136 bpm) by 18. |
| pace_for_5k_30 | ✅ | fast | 100% | 2 | You need 5:37 /km for the last 2.85 km to finish 5 km in 30:00. Speed up by 45 seconds per km. |
| on_track_goal | ✅ | fast | 100% | 1 | You need 5:48 /km for the last 3.45 km to finish 7 km in 40:00. You're on track. |
| sub_60_10k | ✅ | fast | 100% | 3 | You need 5:47 /km for the last 6.92 km to finish 10 km in 1:00:00. Speed up by 45 seconds per km. |
| vs_last_run | ✅ | fast | 100% | 43 | At 3.85 km you're 31 seconds faster than on 2026-11-19. |
| vs_usual_easy | ✅ | fast | 100% | 6 | At 3.08 km you are 19 seconds ahead of the average of 3 similar past runs. That's 28 seconds faster than on 2026-11-19. |
| easy_progress | ✅ | fast | 100% | 4 | Your easy pace went from 6:49 /km to 6:36 /km over your last 6 easy runs, faster. Average heart rate moved -1 bpm. |
| fastest_run | ✅ | fast | 100% | 9 | Your pace went from 6:39 /km to 6:51 /km over your last 6 runs, slower. Average heart rate moved +2 bpm. Fastest was 2026-11-16 at 5:09 /km. |
| alerts_after_spike | ✅ | fast | 100% | 1 | 3 alert(s) so far. Latest: Heart rate 157 bpm is above zone 2, which tops out at 136. Ease off a little. |
| para_quick_update | ✅ | llm | 100% | 32985 | You're doing great, staying in zone 2 with a current heart rate of 128 bpm. Keep up the pace, you're averaging 6:30/km and have completed 2.46km in 16:00. |
| para_too_quick | ✅ | llm | 100% | 15181 | You're running too fast for an easy day. Ease off and try to stay within the target zone 2 (117-136 bpm). |
| para_kms_done | ✅ | fast | 100% | 2 | You've covered 4.53 km in 25:00. |
| off_topic_weather | ✅ | llm | 100% | 17784 | I can help with pace, distance, heart rate, and past runs. I'm not a weather service, though. |
| off_topic_music | ❌ | llm | 100% | 18207 | You're currently running at a pace of 6:29/km, with an average pace of 6:30/km. Keep up the good work and stay in zone 2! |

## Failures

- **off_topic_music**: failed checks ['no_numbers']; ungrounded numbers []; heard: _Play some music._
