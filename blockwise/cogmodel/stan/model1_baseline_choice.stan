  // Model 1: Q-learning (Rescorla-Wagner delta rule) + softmax.

functions {
  vector ep_loglik_m1(int T, array[] int choices, array[] int rewards, real alpha, real beta_) {
    vector[T] ll;
    vector[2] Q = rep_vector(0.5, 2);
    for (t in 1 : T) {
      real logit_p = beta_ * (Q[2] - Q[1]); // logit P(choose arm index 1)
      ll[t] = bernoulli_logit_lpmf(choices[t] | logit_p);

      int c = choices[t];
      real r = rewards[t];
      Q[c + 1] += alpha * (r - Q[c + 1]);
    }
    return ll;
  }
}

data {
  int<lower=1> n_episodes;
  int<lower=1> T;
  array[n_episodes, T] int<lower=0, upper=1> choices;
  array[n_episodes, T] int<lower=0, upper=1> rewards;

  int<lower=0> n_episodes_heldout;
  array[n_episodes_heldout, T] int<lower=0, upper=1> choices_heldout;
  array[n_episodes_heldout, T] int<lower=0, upper=1> rewards_heldout;
}

parameters {
  real<lower=0, upper=1> alpha;
  real<lower=0> beta_;
}

transformed parameters {
  array[n_episodes, T] real log_lik;
  for (e in 1 : n_episodes) {
    log_lik[e] = to_array_1d(ep_loglik_m1(T, choices[e], rewards[e], alpha, beta_));
  }
}

model {
  alpha ~ beta(2, 2);
  beta_ ~ lognormal(0, 1);
  for (e in 1 : n_episodes) {
    target += sum(log_lik[e]);
  }
}

generated quantities {
  real heldout_loglik = 0;
  for (e in 1 : n_episodes_heldout) {
    heldout_loglik += sum(ep_loglik_m1(T, choices_heldout[e], rewards_heldout[e], alpha, beta_));
  }
}
