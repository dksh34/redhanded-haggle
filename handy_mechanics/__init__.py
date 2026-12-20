"""HandyMechanics: 20 sub-engines over the 10-engine ensemble.

Modules:
    deconstructor   Sub-engines 1-4  (video breakdown + canonical remake)
    gold_crossref   Sub-engines 5-8  (10 gold templates + cross reference)
    kinematics      Sub-engines 9-12 (consensus, uncertainty, ranks, dynamics)
    manifold        Sub-engines 13-15 (normal work manifold)
    neural_refiner  Sub-engines 15-16 (dilated SwiGLU refiner + F1 loss)
    online_learner  Sub-engines 17-18 (online auto-learning + test-time cal)
    decoding        Sub-engines 19-20 (calibration + semi-Markov Viterbi)
"""

__all__ = [
    "deconstructor",
    "gold_crossref",
    "kinematics",
    "manifold",
    "neural_refiner",
    "online_learner",
    "decoding",
]
