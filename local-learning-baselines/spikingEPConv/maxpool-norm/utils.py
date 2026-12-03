
import numpy as np
from scipy.signal import butter
import numpy as np
from scipy import signal

def dict_to_str(d):
    """
    Format a dict as a nice human-readable string.  E.g. e.g. {'a':3, 'b': 'aa') becomes "a=3, b='aa'"
    :param dict d: A dict
    :return str: A nice, formatted version of this dict.
    """
    return ', '.join('{}:{}'.format(k, repr(v)) for k, v in d.items())

class RunningAverage(object):

    def __init__(self):
        self._n_samples_seen = 0
        self._average = 0

    def __call__(self, data):
        self._n_samples_seen+=1
        frac = 1./self._n_samples_seen
        self._average = (1-frac)*self._average + frac*data
        return self._average

    @classmethod
    def batch(cls, x):
        return np.cumsum(x, axis=0)/np.arange(1, len(x)+1).astype(np.float)[(slice(None), )+(None, )*(x.ndim-1)]
    
def lowpass(sig, cutoff):
    b, a = butter(N=2, Wn=cutoff)
    new_sig = signal.lfilter(b, a, sig, axis=0)
    return new_sig


def lowpass_random(n_samples, cutoff, n_dim=None, rng = None, normalize = False, slope=0):
    """
    Return a random lowpass-filtered signal.
    :param n_samples:
    :param cutoff:
    :param rng:
    :return:
    """
    assert 0<=cutoff<=1, "Cutoff must be in the range 0 (pure DC) to 1 (sample frequency)"
    base_signal = np.random.randn(n_samples) if n_dim is None else np.random.randn(n_samples, n_dim)
    lowpass_signal = lowpass(base_signal, cutoff)
    if normalize is True:
        lowpass_signal = lowpass_signal/np.std(lowpass_signal)
    elif isinstance(normalize, tuple):
        lower, upper = normalize
        minsig, maxsig= np.min(lowpass_signal, axis=0), np.max(lowpass_signal, axis=0)
        lowpass_signal = ((lowpass_signal - minsig)/(maxsig-minsig)) * (upper-lower) + lower
    if slope != 0:
        ramp = slope*np.arange(len(lowpass_signal))
        lowpass_signal = lowpass_signal+(ramp if n_dim is None else ramp[:, None])
    return lowpass_signal
from six.moves import zip_longest
def izip_equal(*iterables):
    sentinel = object()
    for combo in zip_longest(*iterables, fillvalue=sentinel):
        if any(sentinel is c for c in combo):
            raise ValueError('Iterables have different lengths.  Iterable(s) #{} (of 0..{}) ran out first.'.format([i for i, c in enumerate(combo) if c is sentinel], len(combo)-1))
        yield combo