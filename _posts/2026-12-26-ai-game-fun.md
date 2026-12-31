---
layout: post
title: "Can AI tell which game is more fun?"
date: 2026-12-26
last_updated: 2026-12-31
description: "I asked LLMs to predict how much players like a game from its page. The best ones pick the better-liked of two Steam games about 77% of the time."
post_type: research
authors: ["Sungsoo Ahn"]
categories: [automated-discovery]
tags: [llm-evaluation, llm-judges, games, benchmarks]
toc:
  sidebar: left
related_posts: false
_styles: >
  .gf-pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; margin: 1.5rem 0 0.5rem; }
  .gf-card { border: 1px solid #C8BBD8; border-radius: 10px; padding: 0.8rem; display: flex; flex-direction: column; min-width: 0; }
  .gf-card img { width: 100%; border-radius: 4px; }
  .gf-name { font-weight: 700; margin-bottom: 0.4rem; }
  .gf-text { font-size: 0.88rem; line-height: 1.5; color: #665A75; margin: 0.6rem 0; flex: 1; }
  .gf-scores { display: flex; gap: 1.8rem; font-size: 0.8rem; color: #665A75; border-top: 1px solid #E4DDEC; padding-top: 0.5rem; }
  .gf-scores b { display: block; font-size: 1.4rem; line-height: 1.2; color: #231533; }
  .gf-scores b.gf-ai { color: #7A53EC; }
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
  <em>Note: This post is more of a side project that I work on as a hobby. The results are from December 2026 and have not been peer reviewed.</em>
</p>

## Can we automate game design, before research?

These days I often wonder how to best combine what AI can do with what I can do as a researcher. I am now the PI of a group of 15 people, and I find it surprisingly hard to make full use of AI for coding and research, since I spend most of my time meeting people and on administrative duties. I don't get many chances to work as an individual researcher, to be creative and build something myself. I also don't have the GPUs for large-scale research. So what is the most productive thing I could work on?

My answer: make games. Or rather, make AI make games.

This is not only because I like games. The idea started from thinking about research.

I am very interested in agent-guided research, and optimistic about it (see [our post on HACO](/blog/2026/maskgxt-ai-coscientist/)). I don't think AI will take over research overnight. I expect it to take a larger share of the work as time goes on. I think the hard part is taste: the implicit feeling of whether a research direction is good, or whether a trick is going to work. Taste is hard to pin down, because the quality of research is often subjective. After all, it is the research community that decides it.

Research is also an expensive loop. Many projects, especially ours, take a lot of time and compute. And after all that, only three to five reviewers judge the paper, and they often disagree. In one study of ICLR 2025 (<span id="cite-huang2026"></span>[Huang and Zhou, 2026](#ref-huang2026)), a single reviewer's score had a correlation of only 0.45 with the average of the others. In another study (<span id="cite-si2024"></span>[Si et al., 2024](#ref-si2024)), the best LLM judge could tell good research ideas from bad ones 53% of the time, where a coin flip gives 50%. The human reviewers only reached 56%.

So, as people say, verification is the bottleneck! I looked for something that is similar to research, but easier to automate, and especially something whose quality is easier to measure. I love games, so you can guess where this is going.

A game is software with complicated logic, and we can build AI testers that play it all day. Games can also be a good simulation of real-world logistics. And every game has the same goal, which is to be fun. That is a little more focused than the goal of discovering new knowledge.

Games also get far more reviewers than papers do. Dozens or hundreds of people play a game and say whether they liked it, often within weeks. The games I used carry 4.7 million ratings and reviews. We can measure popularity and sales too. Of course, popularity, fun and sales are different things, and different people want different qualities from a game.

Finally, collecting the data and building a benchmark turned out to be quite feasible, as I show in this post.

## The games I used

The question I want to test is whether an LLM can predict how much people like a game, so I needed games that people have already rated. I used five datasets. Steam is my main test, two sets of game jam games are a second test, and two small text-only sets are a side check. I collected the Steam, Ludum Dare and Itch.io data myself for this project. The other two come from existing sources: the official results of a competition and a published study.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/datasets.svg" class="img-fluid" zoomable=true alt="Five small histograms of player ratings in one row. Steam has 2,497 games with a median of 79% positive reviews. Ludum Dare has 638 games and Itch.io jams 440, with medians of 3.5 and 3.4 out of 5. Interactive fiction has 60 games with a median of 5.8 out of 10, and board games 41 with a median of 58 out of 100." caption="<strong>The five datasets and their player ratings.</strong> Bars show the share of games at each rating. The model sees text and screenshots for the purple sets, and only text for the gray ones. I picked the Steam and jam games to cover low, middle and high ratings, so the shapes do not show how ratings are spread on the whole site." %}

**Steam.** This is the largest store for PC games. I collected games released from 2020 to 2026, split almost evenly across six genres: strategy and card games, roguelikes, puzzle games, RPGs, simulation games and action games. Players don't give a score on Steam. They only say whether they recommend a game, so the rating is the share of positive reviews. Each game has at least 50 reviews, or 30 if it came out in November or December 2026.

**Ludum Dare.** This is a long-running game jam, an event where everyone builds a small game under the same deadline. People can work alone for 48 hours, or as a team for 72 hours. I took games from ten events, from 2022 to 2026. After each event, players rate the games from 1 to 5 in several categories. I use the rating for fun, and the separate rating for graphics becomes useful later.

**Itch.io jams.** Itch.io is a site where anyone can publish a small game, and it also hosts many jams. I took games from nine of them: five years of the GMTK Game Jam and four rounds of the Brackeys Game Jam. In 2025, these gave people about four days and one week. Players rate the games from 1 to 5, and I use the rating for enjoyment (called fun in one of the jams). About 90% of these games can be played in the browser.

**Interactive fiction.** These are games made mostly of text, from the 2026 edition of a yearly competition called [IFComp](https://ifcomp.org/about/comp). Anyone can be a judge. Judges play each game for up to two hours and score it from 1 to 10. The model sees only the short blurb and basic facts like the genre and the length.

**Board games.** These are not games from a shop. They are tic-tac-toe and 40 variants of it, with different board sizes and winning rules, from a study by <span id="cite-collins2026"></span>[Collins et al. (2026)](#ref-collins2026). One example is a 10 by 10 board where four in a row wins. People played one round against each other and then rated how fun it was from 0 to 100. The model sees only the rules.

## The missing piece is a judge

Why would predicting these ratings help to automate game design? Imagine a system that invents a game, builds it, checks whether it is fun, and tries again, thousands of times. How far are we from that?

{% include figure.liquid loading="eager" path="assets/img/blog/game_fun/loop.svg" class="img-fluid" zoomable=true alt="Diagram of a loop with three steps. An LLM generates many small games, an LLM judge predicts how fun each one is, and people play and rate the best ones. Ratings go back to the judge, and scores guide the next games. The judge step is marked as the topic of this post." caption="<strong>How automated game design could work.</strong> This post tests only the second step, the judge. Illustrations are AI-generated." %}

To automate the design of anything, you need a way to generate, a way to judge, and feedback from the real world to keep the judge honest. LLMs can already generate small playable games. But a system that can't tell a fun game from a dull one will just produce more games, not better ones. The hard part is the judge. Once we can measure quality well enough, we can run the rest of the loop with AI designers, playtesters, reviewers and so on.

So I built a test for it. I took the 3,575 Steam and jam games, hid their names, and asked seven LLMs to predict how fun people found each one. In short, given two similar Steam games, the best models give the higher score to the one players liked more about 77% of the time. On small games from game jams, they reach about 80%. One judgment costs about a cent.[^cost]

## What I built

Here is how the test works. I made a new benchmark for this question and ran the models on it myself. The charts below all come from this evaluation, unless the caption says otherwise.

1. **The masking.** I removed the title and the creator from each page, and the jam where there was one. I also used text recognition to drop screenshots that showed a title or a logo. This makes it harder for a model to recognize a game instead of judging it.
2. **The evaluation.** I asked four Claude and three Gemini models to predict the average rating of each game. I also varied whether they see screenshots and how long they think. This gave more than 56,000 scores.
3. **The comparisons.** To see if the models do more than something simple, I trained a word-based model on the same descriptions. On the jams, I also checked how well the players' own graphics ratings predict fun.

### What the model sees

| Dataset | Games | What people rated | What the model sees |
| :--- | ---: | :--- | :--- |
| **Steam, 2020 to 2026** | 2,497 | Share of positive reviews | Store text, 3 screenshots |
| Ludum Dare 50 to 59 | 638 | Fun, 1 to 5 | Description, 3 screenshots |
| Itch.io, 9 jams | 440 | Enjoyment or fun, 1 to 5 | Description, 3 screenshots |
| IFComp 2026 | 60 | Judge score, 1 to 10 | Blurb and basic metadata |
| Board games | 41 | Fun after playing, 0 to 100 | Rules only |

To show what a prediction looks like, here are two Steam games from the data. Both are free online action games released in December 2026. The screenshots are the ones the model sees. The model also reads the masked store description, but here I only give a short summary of it.

<div class="gf-pair">
<div class="gf-card"><div class="gf-name">Game A</div><img src="/assets/img/blog/game_fun/example_a.jpg" alt="Three gameplay screenshots of Game A." loading="lazy" data-zoomable><div class="gf-text">An online multiplayer shooter about pigeons. You play an undercover pigeon agent, and you try to find the other agents before they find you.</div><div class="gf-scores"><div>Players<b>95%</b></div><div>Opus 5.6<b class="gf-ai">85%</b></div></div></div>
<div class="gf-card"><div class="gf-name">Game B</div><img src="/assets/img/blog/game_fun/example_b.jpg" alt="Three gameplay screenshots of Game B." loading="lazy" data-zoomable><div class="gf-text">A five-against-five team battle game set in Japan's Sengoku era. You pick a warlord, buy items, and push toward the enemy base with your team.</div><div class="gf-scores"><div>Players<b>68%</b></div><div>Opus 5.6<b class="gf-ai">74%</b></div></div></div>
</div>

<p class="caption">Two Steam games from my dataset, with short summaries. "Players" is the share of positive reviews, and "Opus 5.6" is what the model predicted.</p>

Players liked Game A more, and Opus predicted that. It found the idea of Game A "funny and easy to grasp". For Game B, it worried that small games of this type "often struggle with low player counts, long matchmaking queues, bots and balance complaints".

This is only one pair, and the accuracies in this post are computed over many of them. The model never sees two games side by side. It scores one game at a time. Afterwards I take pairs of similar games and check whether the one people liked more got the higher score, so guessing would give 50%. On Steam, the two games share the genre, the online mode and whether they are free. They came out within two years of each other and have a similar number of reviews. I leave out pairs with nearly the same rating (less than 10 points apart), so the results do not cover near ties.[^games]

## The main result: Steam

I ran six models on all 2,497 Steam games. The top four are right about 77% of the time, and the differences between them are too small to call a winner. My word model gets 68%. Not every LLM beats it: Haiku 5.5, the smallest Claude model here, gets only 63%.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/steam_accuracy.svg" class="img-fluid" zoomable=true alt="Bar charts of pair accuracy for six models on Steam. On all years the top four models reach 77% to 78% and the word model 68%. On new releases the top four reach 67% to 69% and the word model 64%." caption="<strong>Accuracy of each model on Steam.</strong> Share of pairs ordered correctly, from my evaluation. New releases are games from November and December 2026. Lines are 95% bootstrap intervals that resample developers." %}

**New releases are harder.** Could the models simply remember these games? To check, I looked only at the 461 games released in November and December 2026, on the right of the chart. There the top four models are right 67% to 69% of the time. All six still beat guessing, but the lead of Opus over my word model is only 5 points, and the interval includes zero.

Memory could explain part of the drop. New games also have fewer reviews (a median of 75, against 204 for games from 2020 to 2023), so their ratings are noisier. I can't separate the two yet.

**It works in every genre.** The overall accuracy could also hide a genre where the best models fail, but it does not. The top four models are right 75% to 80% of the time in each of the six genres. Strategy and card games are among the easiest, and simulation games and roguelikes are the hardest.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/steam_genre.svg" class="img-fluid" zoomable=true alt="Table of pair accuracy for six models in six Steam genres. The top four models range from 75% to 80%." caption="<strong>Accuracy by genre on Steam.</strong> From my evaluation, all release years. Both games in a pair have the same genre." %}

## A second test: game jams

Even within a genre, Steam games differ in budget, price and audience. Game jams are more controlled, because everyone works under the same deadline and the games are rated together afterwards. Here are two games from the same Ludum Dare jam.

<div class="gf-pair">
<div class="gf-card"><div class="gf-name">Game C</div><img src="/assets/img/blog/game_fun/example_c.jpg" alt="Three gameplay screenshots of Game C." loading="lazy" data-zoomable><div class="gf-text">You are a vampire at a village festival, and you collect as much blood as you can before sunrise. Heroes are worth more, but farmers are easier.</div><div class="gf-scores"><div>Players<b>3.90</b></div><div>Opus 5.6<b class="gf-ai">3.62</b></div></div></div>
<div class="gf-card"><div class="gf-name">Game D</div><img src="/assets/img/blog/game_fun/example_d.jpg" alt="Three gameplay screenshots of Game D." loading="lazy" data-zoomable><div class="gf-text">You are a farmer in a cold, dark village, and you pick tomatoes before the time runs out. It has seven levels that get harder.</div><div class="gf-scores"><div>Players<b>2.89</b></div><div>Opus 5.6<b class="gf-ai">2.75</b></div></div></div>
</div>

<p class="caption">Two Ludum Dare games from my dataset, with short summaries. Ratings are for fun, out of 5.</p>

Opus liked that Game C has "a risk/reward choice between safe farmers and more valuable heroes". It found Game D "functional and atmospheric but monotonous".

I compared all seven models on the jams in the same way. Pairs always come from the same jam, have a similar number of ratings, and differ by at least 0.3 points out of 5.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/model_accuracy.svg" class="img-fluid" zoomable=true alt="Bar chart of pair accuracy for seven models on Ludum Dare and Itch.io. Opus 5.6 leads with 80% and 79%." caption="<strong>Accuracy of each model on game jams.</strong> Share of same-jam pairs ordered correctly, from my evaluation on 9,126 Ludum Dare and 6,501 Itch.io pairs. 50% is a coin flip, and thin lines are 95% bootstrap intervals that resample whole jams." %}

Opus leads here with 80% on Ludum Dare and 79% on Itch.io, and most other models are close behind. It beats my word model by 15 and 20 points. Asking the models to think longer changed the accuracy by 1.5 points or less.

## The clearer the preference, the better the judge

In both tests, even the best models still get between a fifth and a quarter of the pairs wrong. To see which pairs these are, I grouped all pairs by how far apart the two player ratings are. The pattern is the same on all three sites. The mistakes are mostly in close calls.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/fun_gap.svg" class="img-fluid" zoomable=true alt="Three line charts. Accuracy of Opus rises with the rating gap: from 69% to 90% on Steam, 70% to 96% on Ludum Dare, and 72% to 94% on Itch.io." caption="<strong>Accuracy by the gap between the two player ratings.</strong> From my evaluation, using the same pairs as above." %}

On Steam, Opus is right 69% of the time when the two games are 10 to 15 points apart, and 90% when they are at least 40 points apart. On the jams, it reaches about 95% when the gap is 1.5 points or more.

I turned to games because I expected their quality to be easier to measure than that of research. So how does this compare with judging research? I put my results next to numbers that other papers report for peer review. The setups differ and the research papers mostly used earlier models, so this is only a rough picture.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/research_vs_games.svg" class="img-fluid" zoomable=true alt="Bar chart of correlation between predicted and human scores. Research: 0.20 to 0.45. Games: 0.48 to 0.83." caption="<strong>Agreement with human scores, research and games.</strong> Spearman correlation, where 1 means the same order. Purple bars are from my evaluation. Gray bars are reported by <a href='#ref-huang2026'>Huang and Zhou (2026)</a> and <a href='#ref-zhao2025'>Zhao et al. (2025)</a>." %}

In this picture, the predictions agree with people more for games (0.48 to 0.83) than for research (0.20 to 0.45).

## Is it just picking the prettier game?

The models see screenshots, so a high score could simply mean that a game looks good. Is this what happens? Partly, but not only. To test this, I ran the models with and without the three screenshots. On Steam, the screenshots add only 1 to 2 points for Opus, Sonnet and Gemini 4 Neon, and do not clearly help Haiku. On the jams, they add 7 to 8 points for Opus, so it is fair to ask if it just likes good graphics.

Ludum Dare can answer this, because its players rate graphics separately from fun. I split the pairs into three groups, depending on whether the more fun game also has the better graphics. In the last group, a judge that only follows looks would get every pair wrong.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/looks.svg" class="img-fluid" zoomable=true alt="Bar chart of right answers out of 100 pairs. When the more fun game also looks better, screenshots raise Opus from 73 to 87. When both look the same, from 73 to 75. When the more fun game looks worse, they lower it from 72 to 67." caption="<strong>When do screenshots help?</strong> Pairs that Opus 5.6 orders correctly on Ludum Dare, from my evaluation. Two games look about the same when their graphics ratings are within 0.25 points." %}

Even when the more fun game looks worse, Opus still gets 67 out of 100 right, so it is not just following looks. But it would have done better there without the screenshots (72). Good graphics do pull it in the wrong direction sometimes. Itch.io shows the same pattern.

However, graphics are not the only thing a model can get from screenshots. They can also show how a game plays. A good example from my data is [Pawn Patron](https://theatrejs.github.io/ludum-dare-59), a solo entry in Ludum Dare 59. Its description says you send "instructions" to defeat pawns, but never says what they are.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/pawn_patron.jpg" class="img-fluid rounded" zoomable=true alt="Three screenshots of Pawn Patron: a chessboard with pawns, a golden king, and cards showing L-shaped moves." caption="<strong>The three screenshots of Pawn Patron that the model saw.</strong> They come from the creator's Ludum Dare page." %}

From the text alone, Opus predicted 3.23 and worried that "choosing instructions under time pressure can feel confusing". With the screenshots, it worked out the game: "You pick one of a few knight-move cards to capture pawns, while the Greedy King's column attack adds time pressure to what would otherwise be a slow chess puzzle." Its new prediction was 3.72. Players gave it 3.66.

## Fun is not popularity

I said at the beginning that popularity and fun are different things. The data agree: on Steam, a game's rating has almost nothing to do with how many reviews it gets (the correlation is 0.07). To see if the models can also tell the two apart, I ran a second experiment. I took the same 461 new Steam games and asked four models two separate questions about each one: what will the rating be, and how many reviews will it get? As a comparison, I trained simple models on about 27,000 older Steam games, using facts like the price, the genre and the studio's earlier games.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/fun_vs_popularity.svg" class="img-fluid" zoomable=true alt="Dot chart. Predicted ratings match real ratings but not review counts, and predicted review counts match real review counts but not ratings." caption="<strong>Predicting fun and predicting popularity.</strong> Spearman correlations from my experiment on 461 new Steam games. The dashed line is the best of my simple models, and lines are 95% intervals." %}

The answers split cleanly. When Opus predicts the rating, it tracks the real rating (0.48) and hardly the number of reviews (0.08). When it predicts the number of reviews, this flips (0.47 with reviews, −0.10 with ratings). All four models do the same.

## What I am less sure about

**How much is memory.** On Steam, Opus falls from 81% on games from 2020 to 2023 to 69% on the newest ones. The jams do not show such a steady drop. A fairer test needs more new games, with more reviews each.

{% include figure.liquid loading="lazy" path="assets/img/blog/game_fun/by_year.svg" class="img-fluid" zoomable=true alt="Line charts of accuracy by year on Ludum Dare, Itch.io and Steam. Steam falls from above 80% to below 70% on new releases." caption="<strong>Accuracy by release year.</strong> From my evaluation. &quot;New&quot; is November and December 2026." %}

**The text-only sets are small.** On the 41 board games from Collins et al., six of the seven models reach a correlation of 0.69 to 0.74 with how fun people found the games after playing. In the same study, people who had only read the rules reach 0.59. But with only 41 games the difference is within the noise.

**Judging a page is not playing a game.** The model never touches the controls. And all of these games were made by people who weren't trying to please an LLM judge. A generator that is optimized against the judge might find pages that look fun and games that aren't.

## Closing remarks

So, can we automate game design? Not yet, but one of the missing pieces looks within reach. From a description and three screenshots, an LLM can often tell which of two games people enjoyed more. It is most reliable when people clearly prefer one game, and it treats fun and popularity as different things.

It is still a judge of pages, not of play. It can be swayed by good graphics, and it is weaker on new commercial games. I would trust it to sort a large pile of games, and leave the last word to the people who play them.

Games are also a good place to study taste itself. Many people play them, and they tell us quickly whether we got it right. If we learn how to build taste into an AI for games, I hope some of it will carry back to research.

## References

- <span id="ref-collins2026"></span>Collins, K. M., Zhang, C. E., Wong, L., et al. (2026). People use fast and flat simulation to reason about new games. [arXiv:2510.11503](https://arxiv.org/abs/2510.11503). <a href="#cite-collins2026" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-huang2026"></span>Huang and Zhou (2026). Comparative Evaluation of LLM-Based Review Paradigms for Academic Paper Quality Assessment. [arXiv:2610.41391](https://arxiv.org/abs/2610.41391). <a href="#cite-huang2026" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-si2024"></span>Si, C., Yang, D. & Hashimoto, T. (2024). Can LLMs Generate Novel Research Ideas? A Large-Scale Human Study with 100+ NLP Researchers. [arXiv:2409.04109](https://arxiv.org/abs/2409.04109). <a href="#cite-si2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-zhao2025"></span>Zhao et al. (2025). NAIPv2: Debiased Pairwise Learning for Efficient Paper Quality Estimation. [arXiv:2509.25179](https://arxiv.org/abs/2509.25179).

---

[^cost]: At December 2026 list prices, without caching or batch discounts, Opus 5.6 at low reasoning effort costs about 1.2 USD to judge 100 games. Prompt length is estimated from character counts. Unless noted, all results use low effort.

[^games]: The example games are [Pigeon Agents](https://store.steampowered.com/app/5538620) (A), [Nobunaga Arena](https://store.steampowered.com/app/5641330) (B), [Harvest Village](https://ldjam.com/events/ludum-dare/52/harvest-village) (C) and [Tomato Harvesting](https://ldjam.com/events/ludum-dare/52/tomato-harvesting) (D). The screenshots belong to their creators.
