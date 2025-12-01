```bash
# f: a patch encoder network
# K: the number of categories
# ua: categories unit area over dataset (K)
# d: unit area momentum rate
ua = ones(K)/K # init to uniform distribution
for e in range(epochs):

    for x, t in loader: # load minibatch x with b samples and multilabels t (b x K)
        xg = augment(x, crop=false) # preserve multilabel consistency
        xl = augment(x, crop=true) # random views

        pg, pl = f(xg), f(xl) # output patch predictions (b x n x K)

        # pull most correct features, push worst mistaken features
        loss_mce = MCE(t, pg.max(dim=1)) # Global Max Pooling

        ua_b = ua * t.sum(dim=0) # get current batch target area 
        ua_b = ua_b / ua_b.sum()
        qg, ql = ot(pg, ua_b), ot(pl, ua_b) # balance clusters

        loss_swap = CE(qg, pl)/2 + CE(ql, pg)/2 # maximize local-global similarity

        loss = loss_mce + loss_swap 

        loss.backward() # back-propagate
        update(f) # SGD

    # unit area offline update
    ua_e = zeros(K) # area in epoch e 
    for x, t in loader:
        ua_e += f(x,t).sum(dim=(0,1)) # masked categories area over batch (K)
    
    ua = d*ua + (1-d)*ua_e/ua_e.sum() # update unit area rate

def CE(q, p):
    return - (q * log(p)).sum(dim=1).mean()
  
def MCE(t, p):
    return - (t * log(p) + (1-t) * log(1-p)).sum(dim=1).mean()
```