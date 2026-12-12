# Explanation ratings by Codex

Two separate Codex sessions each scored the same 60 explanations using the [project rubric](../rubric.md). Each session received its own reading order and A/B assignments and worked without the other session’s scores. The explanations cover 30 applications with one Gemini response and one template response per application. Both sessions used the same AI system.

| Explanation | Clarity, pass 1 | Clarity, pass 2 | Mean clarity | Mean correctness of reasons | Mean factuality |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemini | 4.23 | 4.23 | 4.23 | 5.00 | 5.00 |
| Template | 4.77 | 4.90 | 4.83 | 5.00 | 5.00 |

All three mean scores use a five-point scale and 60 ratings per method. Both passes credited every explanation with naming all three leading reasons. Neither pass identified an unsupported factual claim in these 60 explanations.

### Where the readings differed

The two passes gave the same clarity score to 56 of 60 texts. For template cases C14, C21, C22 and C25, the first pass gave 4 and the second gave 5. Each of these answers describes a missing feature. For example, in C14 the first pass had to reread the line “External credit score 1 = missing increases risk.” The second pass found the direction clear from the list.

### Reproduce the numbers

The reviewer identifiers in the two CSVs specify their A/B layout. Every comment identifies its Codex session. Run the following command from the project root to reproduce the rubric scores as JSON.

```sh
python3 scripts/ratings.py summarize --forms-dir eval/ai_ratings
```

[Pass 1](rater1.csv) · [Pass 2](rater2.csv) · [Human evaluation](../ratings/summary.md)
