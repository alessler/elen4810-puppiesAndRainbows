function value = nmi(A, B, numBins)
% NMI Normalized mutual information between two images of the same size.
%   value = nmi(A, B) returns (H(A) + H(B)) / H(A,B), which runs from 1
%   (statistically independent) to 2 (identical). Higher means better aligned.
%   numBins is the number of intensity bins per image (default 64).

    if nargin < 3
        numBins = 64;
    end

    A = double(A(:));
    B = double(B(:));

    % Joint histogram, normalised to a joint probability distribution
    edgesA = linspace(min(A), max(A), numBins + 1);
    edgesB = linspace(min(B), max(B), numBins + 1);
    pAB = histcounts2(A, B, edgesA, edgesB);
    pAB = pAB / sum(pAB(:));

    % Marginal distributions
    pA = sum(pAB, 2);
    pB = sum(pAB, 1);

    % Shannon entropies; empty bins are skipped because 0*log(0) is taken as 0
    entropy = @(p) -sum(p(p > 0) .* log2(p(p > 0)), "all");

    value = (entropy(pA) + entropy(pB)) / entropy(pAB);
end
