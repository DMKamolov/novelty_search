---
layout: page
title: Searching without a goal
---

<!--
HOW TO USE THIS FILE
Every block marked "YOUR WORDS" is for you to write yourself (the course rules say the final
text on your site must be your own). The prompts under each one are only questions to answer;
delete them once you have written the section. Everything else (headings, figures, links)
is structure you can keep, move or delete.
-->

**[YOUR WORDS: one or two sentences saying what this project asks and what you found.]**

[Run the code on GitHub](https://github.com/DMKamolov/novelty_search) ·
[Watch two evolved robots](viewer/) ·
[Build your own maze](playground/)

## The question

**[YOUR WORDS]**
- What happened in your Prisoner's Dilemma project that made you curious about this?
- What is deception, in your own example?
- What did Lehman and Stanley claim, and what are you testing?

## How it works

**[YOUR WORDS]**
- The maze and the robot: what it senses, how it moves, what a "step" is.
- What fitness rewards, and why that is a trap in the hard maze.
- What novelty rewards, in your own small example.
- What random selection is there to rule out.

![Where robots ended up in the hard maze, by method](figures/endpoints_hard.png)

**[YOUR WORDS: one sentence telling the reader what to notice in this map.]**

## Results

<!-- Paste the table from figures/summary.md here after running nsmaze.plots. -->

![Share of hard-maze runs that found the exit over time](figures/success_hard.png)

![Share of medium-maze runs that found the exit over time](figures/success_medium.png)

**[YOUR WORDS]**
- Did your results match the paper? Where did they differ, and why might that be?
- What surprised you?

## Inside the robots

[Open the network viewer](viewer/) to watch a novelty-evolved robot and a fitness-evolved
robot side by side, with each robot's network firing as it steers.

**[YOUR WORDS: what to look for in the viewer, and what you noticed yourself.]**

## How my version differs from the original

**[YOUR WORDS]**
- Fixed network instead of NEAT, generational GA, smaller budget.
- The sensor quirk you found in the original code.

## What I learned

**[YOUR WORDS]**

## Sources

<!-- Check each citation yourself before publishing (course rule). -->
- Lehman, J. & Stanley, K. O. (2011). Abandoning objectives: Evolution through the search for novelty alone. *Evolutionary Computation*, 19(2).
- Lehman, J. & Stanley, K. O. (2008). Exploiting open-endedness to solve problems through the search for novelty. *ALIFE XI*.
- Gomes, J., Mariano, P. & Christensen, A. L. (2015). Devising effective novelty search algorithms: A comprehensive empirical study. *GECCO 2015*.
- Cuccu, G. & Gomez, F. (2011). When novelty is not enough. *EvoApplications 2011*.
- Lehman, J. *Novelty Search C++* (original maze files and code): <https://github.com/jal278/novelty-search-cpp>
