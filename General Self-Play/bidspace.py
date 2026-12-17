# observations, bid sampling, auction clearing, policy update rules
import torch

import config as cfg


def play(bids):                       
    top, _ = bids.max(dim=1, keepdim=True)
    share = (bids == top).float()    
    return share / share.sum(dim=1, keepdim=True).clamp_min(1.0)


def obs(v):  return torch.stack([v, torch.full_like(v, 1.0 / cfg.N)], -1)


def sample_bids(policy, v):
    mu, kappa = policy(obs(v))
    a = (mu * kappa).clamp_min(1.0)
    b = ((1 - mu) * kappa).clamp_min(1.0)
    S = torch.distributions.Beta(a, b).rsample()     
    return v * S, S, mu, kappa


## entropy computation
def beta_entropy(mu, kappa):
    a = (mu * kappa).clamp_min(1.0)
    b= ((1.0 - mu) * kappa).clamp_min(1.0)
    return torch.distributions.Beta(a, b).entropy()


## Reinforce Update Rule

def selfplay_step(policy, opt, field=None, M=cfg.M_STEP, ent_coef=0.0):
    grid, qs = field_cdf(policy) if field is None else field 

    v = torch.rand(M, cfg.N, device=cfg.DEVICE)
    bid, S, mu, kappa = sample_bids(policy, v)

    a = (mu * kappa).clamp_min(1.0)
    bpar = ((1.0 - mu) * kappa).clamp_min(1.0)
    dist = torch.distributions.Beta(a, bpar)
    logp = dist.log_prob(S.clamp(1e-6, 1 - 1e-6))   # same (a,b) as sampling

    Fb = interp_F(bid, grid, qs)
    payoff = Fb ** (cfg.N - 1) * cfg.u(v - bid) # individual payoff, F fixed

    with torch.no_grad():   # v-binned baseline
        idx = (v.clamp(0, 0.999) * 20).long()
        base = torch.zeros_like(payoff)
        for k in range(20):
            m = idx == k
            if m.any(): base[m] = payoff[m].mean()
        adv = payoff - base 
        adv = adv / (adv.std() + 1e-8)

    ent = dist.entropy().mean()
    loss = -(logp * adv).mean() - ent_coef * ent

    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)    # stops NaN spiral
    opt.step()
    return payoff.mean().item(), mu.mean().item(), kappa.mean().item(), ent.item()


## Pseudo Gradient Update Rule

# building an empirical CDF of rival bids
@torch.no_grad()
def field_cdf(policy=None, K=cfg.K_CDF, n=cfg.N_FIELD):
    b, _, _, _ = sample_bids(policy, torch.rand(n, device=cfg.DEVICE))
    grid = torch.cat([b.new_zeros(1), torch.quantile(b, torch.linspace(0, 1, K, device=cfg.DEVICE)), b.new_ones(1)])
    qs   = torch.cat([b.new_zeros(1), torch.linspace(0, 1, K, device=cfg.DEVICE), b.new_ones(1)])
    return grid, qs

# perform linear interpolation for a given bid
def interp_F(x, grid, qs):
    x = x.clamp(grid[0], grid[-1] - 1e-9)
    i = torch.searchsorted(grid, x).clamp(1, len(grid) - 1)
    w = (x - grid[i - 1]) / (grid[i] - grid[i - 1]).clamp_min(1e-12)
    return (qs[i - 1] + w * (qs[i] - qs[i - 1])).clamp(1e-6, 1 - 1e-6)

# optimises toward the analytical solution
def pseudo_step(policy, opt, field=None, M=cfg.M_STEP, h=cfg.H_DIFF, ent_coef=0.0):
    grid, qs = field_cdf(policy) if field is None else field
    v = torch.rand(M, cfg.N, device=cfg.DEVICE)
    bid, _, mu, kappa = sample_bids(policy, v)

    Fb = interp_F(bid, grid, qs)
    fb = (interp_F(bid + h, grid, qs) - interp_F(bid - h, grid, qs)) / (2 * h)
    win, d_win = Fb ** (cfg.N - 1), (cfg.N - 1) * Fb ** (cfg.N - 2) * fb
    
    s = v - bid
    U, dU = cfg.u(s), cfg.du(s)
    d_pay = d_win * U - win * dU
    eu = (win * U).mean().item()
    mu_bar    = mu.mean().item()
    kappa_bar = kappa.mean().item()                  

    a = (mu * kappa).clamp_min(1.0)
    bpar = ((1.0 - mu) * kappa).clamp_min(1.0)
    ent = torch.distributions.Beta(a, bpar).entropy().mean()
    
    loss = -(d_pay.detach() * bid).mean() - ent_coef * ent            
    opt.zero_grad(); loss.backward(); opt.step()
    return eu, mu_bar, kappa_bar, ent.item()
