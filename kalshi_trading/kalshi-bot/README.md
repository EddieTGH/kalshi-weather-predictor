    # Kalshi Trading
    ## Core Concept
    We want to make a framework that makes implementing diverse Kalshi trading strategies easy and painless. The strategies we will implement are below. This list is intended to be dynamic, so the list will be added to and list items modified as our understanding of the problem space changes.

    We want to meaningfully abstract the Kalshi API to make this work seemlessly.
    ## Strategies
    ### Buy Low, Sell High (Sport)
    The idea here is simple. Whenever sports are valued at 1-2% before the match begins, those odds are too low. The idea here is that if a team is likely **at one point during the game** to have a higher probability of winning (say 2-4%, still low), that this strategy will work.

    We will use the API to take advantage of these trades as soon as they come available.