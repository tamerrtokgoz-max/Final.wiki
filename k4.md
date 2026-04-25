## Connect-X: Advanced AI Agent
This repository contains a high-performance AI agent designed for the Kaggle Connect-X competition. The agent utilizes a combination of classical game theory algorithms and bit-level optimizations to achieve deep look-ahead capabilities.

## Key Technical Features
Bitboard Representation: Instead of traditional 2D arrays, the game board is represented as two 64-bit integers. This allows for near-instantaneous win-checking and move simulation using bitwise operators (&, |, <<).

Negamax with Alpha-Beta Pruning: An optimized variant of the Minimax algorithm that significantly reduces the number of nodes evaluated in the search tree.

Move Ordering Heuristics: To maximize Alpha-Beta pruning efficiency, the agent prioritizes moves starting from the center columns, where the most winning combinations are possible.

Iterative Deepening: The search depth is dynamically adjusted based on the 2-second per-move time limit, ensuring the best possible move is found without timeout.

https://www.kaggle.com/code/tamertokgz/connect-x/
https://huggingface.co/spaces/TamerTokgoz/Connect_X

<img width="674" height="610" alt="image" src="https://github.com/user-attachments/assets/3b843424-69eb-4e3f-92d7-e7395e00266b" />
