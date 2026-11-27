""" process a candidate linkage by drawing sample tracklets and testing range/range-rate hypotheses.
Operates on a single linkage, and teh tracklet indexing needs to reflect that.

return iterators of (tracklet index, (range, range-rate))
"""
function sample_linkage_ranging(observations, tracklets, pdp, gm, c;
    n_samples = 10,
    kwargs...
)
    n_samples = min(n_samples, length(tracklets))
    idxs = sample(eachindex(tracklets), n_samples; replace = false)

    # return an iterator
    # easier to handle dumping output
    iter = Iterators.map(idx -> (idx, ranging_filter(observations, tracklets[idx], pdp, gm, c; kwargs...)), idxs)
    filt = Iterators.filter(x -> !isnothing(x[2]), iter)
    return filt

    # map to the indices of each filtered linkage?
    # return Iterators.map(x -> , filt)
end

""" returns nothing if no range tests pass the time coverage requirements
"""
function ranging_filter(observations, tracklet, pdp, gm, c;
    dt_trk_min = 5/60/24,
    dt_trk_max = 2/24,
    dt_stencil = 0.4,
    n_trk_min  = 3,
    X2_max = 2*deg2rad(0.01)^2
)
    best  = nothing
    X2    = Inf
    times = map(o -> o.time, observations)

    inliers = falses(length(observations))
    for (p1, dp) in pdp
        inliers .= false
        _X2 = 0.0
        for (i, resids) in enumerate(generate_ranging_residuals(observations, tracklet, p1, dp, gm, c))
            X2i    = dot(resids, resids)

            if X2i < X2_max
                inliers[i] = true
                _X2 += X2i
            end
        end

        _X2 /= sum(inliers)
        if _X2 < X2 && is_discoverable(times[inliers]; window = dt_stencil, n_nights = n_trk_min, dt_min = dt_trk_min, dt_max = dt_trk_max)
            X2 = _X2
            best = (p1, dp)
        end
    end

    return best
end

function generate_ranging_residuals(observations, tracklet, p1, dp, gm, c)
    obs1 = observations[tracklet[1]]
    obs2 = observations[tracklet[2]]

    x = generate_ranging_state(p1, dp, obs1, obs2, gm, c)

    return Iterators.map(o -> resids = Kepler.compute_residuals(o, x, c), observations)
end

""" dp is inertial velocity in the line of sight direction (does not include the observer velocity)
"""
function generate_ranging_state(p1, dp, obs1, obs2, gm, c)
    dt = (obs2.time-obs1.time)
    ovel = (obs2.position - obs1.position)/dt
    dpo  = dot(ovel, obs1.angles) #
    p2   = p1 + (dp - dpo)*(obs2.time-obs1.time) # have to subtract out the observer velocity
    pos1 = p1*obs1.angles + obs1.position
    pos2 = p2*obs2.angles + obs2.position
    vel1 = (pos2 - pos1)/dt
    return Kepler.Cartesian(pos1, vel1, obs1.time - p1/c, gm)
end