---
layout: post
title: "Can AI tell which game is more fun?"
date: 2026-12-26
last_updated: 2026-12-26
description: "I asked seven LLMs to predict how fun a game is from its page. The best one picks the more fun of two games about 80% of the time."
post_type: research
editorial_status: ai-generated
authors: ["Sungsoo Ahn"]
categories: [automated-discovery]
tags: [llm-evaluation, llm-judges, games, benchmarks]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
  <em>Note: This post summarizes an ongoing side project. The results are from December 2026 and have not been peer reviewed.</em>
</p>

## Can we automate game design?

Imagine a system that invents a game, builds it, checks whether it is fun, and tries again, thousands of times. How far are we from that?

{% include figure.liquid loading="eager" path="assets/img/blog/game_fun/loop.svg" class="img-fluid" zoomable=true alt="Diagram of a loop with three steps. An LLM generates many small games, an LLM judge predicts how fun each one is, and people play and rate the best ones. Ratings go back to the judge, and scores guide the next games. The judge step is marked as the topic of this post." caption="<strong>How automated game design could work.</strong> This post tests only the second step, the judge. Illustrations are AI-generated." %}

To automate the design of anything, you need a way to generate, a way to judge, and feedback from the real world to keep the judge honest. LLMs can already generate small playable games. But a system that can't tell a fun game from a dull one will just produce more games, not better ones. The hard part is the judge.

So I tested one. I showed LLMs the page of a game, with its name hidden, and asked how fun players would find it. Given two games from the same game jam, Claude Opus 5.6 gives the higher score to the one players enjoyed more about 80% of the time. One judgment costs about a cent.[^cost]

## Why games

Why not automate research instead? I keep wondering whether game design should come first, because fun is much easier to measure than research taste.

A paper usually gets three or four reviewers, and they often disagree. In one study of ICLR 2025 (<span id="cite-huang2026"></span>[Huang and Zhou, 2026](#ref-huang2026)), a single reviewer's score had a correlation of only 0.45 with the average of the others. In another study (<span id="cite-si2024"></span>[Si et al., 2024](#ref-si2024)), the best LLM judge could tell good research ideas from bad ones 53% of the time, where a coin flip gives 50%. The human reviewers only reached 56%.

A game gets a crowd. Dozens or hundreds of people play it and say whether they liked it, often within weeks. The games I used carry 4.7 million ratings and reviews.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/research_vs_games.svg" class="img-fluid" zoomable=true alt="Bar chart of correlation between predicted and human scores. Research: 0.20 to 0.45. Games: 0.48 to 0.83." caption="Spearman correlation with human scores. This is not a controlled comparison: the research numbers come from <a href='#ref-huang2026'>Huang and Zhou (2026)</a> and <a href='#ref-zhao2025'>Zhao et al. (2025)</a>, which mostly used earlier models." %}

## The test

My main test is game jams, where everyone builds a game under the same deadline and then rates each other's games. I used 638 games from Ludum Dare and 440 from Itch.io jams. I also collected 2,497 Steam games, 60 interactive fiction entries, and 41 board games described only by their rules.

For the jam and Steam games, the model sees the creator's description and three gameplay screenshots. I masked the title, creator and jam, and dropped screenshots that showed title screens or logos.

The model scores one game at a time. Afterwards I take pairs of games and check whether the one people liked more got the higher score. Jam pairs always come from the same jam, have a similar number of ratings, and differ by at least 0.3 points out of 5. Closer pairs are left out, so the 80% does not cover near ties.

## It works, and it is best when people agree

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/model_accuracy.svg" class="img-fluid" zoomable=true alt="Bar chart of pair accuracy for seven models on Ludum Dare and Itch.io. Opus 5.6 leads with 80% and 79%." caption="Share of same-jam pairs ordered correctly. 50% is a coin flip, and thin lines are 95% bootstrap intervals that resample whole jams." %}

I did not train Opus on these ratings, and it still beats a simple word model that I did train on them, by 15 points on Ludum Dare and 20 on Itch.io. Most of the other models are close behind. Asking them to think longer changed jam accuracy by 1.5 points or less.

The mistakes are mostly in close calls. When two games are 0.3 to 0.5 points apart, Opus is right about 70% of the time. When they are 1.5 points or more apart, it is right about 95% of the time.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/fun_gap.svg" class="img-fluid" zoomable=true alt="Line chart. Accuracy rises from about 70% at the smallest rating gap to about 95% at the largest." caption="Accuracy by how far apart the two human ratings are." %}

## Is it just picking the prettier game?

Partly, but not only. It is a fair worry, because adding screenshots raises the accuracy of Opus by 7 to 8 points.

Ludum Dare players rate graphics separately from fun, so I can look at pairs where the more fun game has the *worse* graphics. A judge that only follows looks would get all of these wrong. Opus gets 67% right.

But screenshots do pull it toward the prettier game. On those same pairs, it gets 72% from the description alone. Itch.io shows the same pattern.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/looks.svg" class="img-fluid" zoomable=true alt="Dot chart comparing accuracy with and without screenshots. Screenshots help most when the more fun game also looks better, and hurt when it looks worse." caption="Accuracy of Opus 5.6, with pairs grouped by the players' own graphics ratings." %}

Screenshots can also show how a game plays. A good example is [Pawn Patron](https://theatrejs.github.io/ludum-dare-59), a solo entry in Ludum Dare 59. Its description says you send "instructions" to defeat pawns, but never says what they are.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/pawn_patron.jpg" class="img-fluid rounded" zoomable=true alt="Three screenshots of Pawn Patron: a chessboard with pawns, a golden king, and cards showing L-shaped moves." caption="Pawn Patron. Screenshots from the creator's Ludum Dare page." %}

From the text alone, Opus predicted 3.23 and worried that "choosing instructions under time pressure can feel confusing". With the screenshots, it worked out the game: "You pick one of a few knight-move cards to capture pawns, while the Greedy King's column attack adds time pressure to what would otherwise be a slow chess puzzle." Its new prediction was 3.72. Players gave it 3.66.

## Fun is not popularity

On Steam, a game's rating has almost nothing to do with how many reviews it gets (the correlation is 0.07). So I asked four models two separate questions about the same 461 new games: what will the rating be, and how many reviews will it get?

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/fun_vs_popularity.svg" class="img-fluid" zoomable=true alt="Dot chart. Predicted ratings match real ratings but not review counts, and predicted review counts match real review counts but not ratings." caption="Correlations on Steam games released in November and December 2026." %}

The answers split cleanly. When Opus predicts the rating, it tracks the real rating (0.48) and hardly the number of reviews (0.08). When it predicts the number of reviews, this flips (0.47 with reviews, −0.10 with ratings). All four models do the same.

## What I am less sure about

**New commercial games are harder.** Could the models simply remember these games? To check, I looked at the 461 Steam games released in November and December 2026. Opus is right 69% of the time there, against 81% on games from 2020 to 2023. It still beats chance, but its lead over the simple word model is only 5 points, and the interval includes zero. Memory could explain part of the drop. New games also have fewer reviews (a median of 75, against 204), so their ratings are noisier. I can't separate the two yet.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/by_year.svg" class="img-fluid" zoomable=true alt="Line charts of accuracy by year on Ludum Dare, Itch.io and Steam. Steam falls from above 80% to below 70% on new releases." caption="Accuracy by release year. &quot;New&quot; is November and December 2026." %}

**The text-only sets are small.** On the 41 board games, six of the seven models reach a correlation of 0.69 to 0.74 with how fun people found them after playing. People who only read the rules reach 0.59. But with only 41 games the difference is within the noise.

**Judging a page is not playing a game.** The model never touches the controls. And all of these games were made by people who weren't trying to please an LLM judge. A generator that is optimized against the judge might find pages that look fun and games that aren't.

## Closing remarks

So, can we automate game design? Not yet, but one of the missing pieces looks within reach. From a description and three screenshots, an LLM can often tell which of two games people enjoyed more. It is most reliable when people clearly prefer one game, and it treats fun and popularity as different things.

It is still a judge of pages, not of play. It can be swayed by good graphics, and it is weaker on new commercial games. I would trust it to sort a large pile of games, and leave the last word to the people who play them.

Games are also a good place to study taste itself. Many people play them, and they tell us quickly whether we got it right. If we learn how to build taste into an AI for games, I hope some of it will carry back to research.

## References

- <span id="ref-huang2026"></span>Huang and Zhou (2026). Comparative Evaluation of LLM-Based Review Paradigms for Academic Paper Quality Assessment. [arXiv:2610.41391](https://arxiv.org/abs/2610.41391). <a href="#cite-huang2026" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-si2024"></span>Si, C., Yang, D. & Hashimoto, T. (2024). Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study with 100+ NLP Researchers. [arXiv:2409.04109](https://arxiv.org/abs/2409.04109). <a href="#cite-si2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-zhao2025"></span>Zhao et al. (2025). NAIPv2: Debiased Pairwise Learning for Efficient Paper Quality Estimation. [arXiv:2509.25179](https://arxiv.org/abs/2509.25179).

---

[^cost]: At December 2026 list prices, without caching or batch discounts, Opus 5.6 at low reasoning effort costs 1.22 USD to judge 100 games. Prompt length is estimated from character counts. Unless noted, all results use low effort.
