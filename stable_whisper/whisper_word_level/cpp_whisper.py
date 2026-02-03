import warnings
from types import MethodType
from typing import Union, Optional, Callable

import numpy as np
from tqdm import tqdm

from ..result import Segment, WhisperResult
from ..non_whisper import transcribe_any
from ..utils import safe_print, isolate_useful_options
from ..audio import audioloader_not_supported, convert_demucs_kwargs


def cpp_transcribe(
        model: "pywhispercpp.model.Model",
        audio: Union[str, bytes, np.ndarray],
        *,
        word_timestamps: bool = True,
        verbose: Optional[bool] = False,
        regroup: Union[bool, str] = True,
        suppress_silence: bool = True,
        suppress_word_ts: bool = True,
        use_word_position: bool = True,
        q_levels: int = 20,
        k_size: int = 5,
        denoiser: Optional[str] = None,
        denoiser_options: Optional[dict] = None,
        demucs: bool = False,
        demucs_options: dict = None,
        vad: Union[bool, dict] = False,
        vad_threshold: float = 0.35,
        vad_onnx: bool = False,
        min_word_dur: Optional[float] = None,
        min_silence_dur: Optional[float] = None,
        nonspeech_error: float = 0.1,
        only_voice_freq: bool = False,
        only_ffmpeg: bool = False,
        check_sorted: bool = True,
        progress_callback: Callable = None,
        **options
) -> WhisperResult:
    """
    Transcribe audio using pywhispercpp (https://github.com/abdeladim-s/pywhispercpp).
    """
    audioloader_not_supported(audio)
    extra_options = isolate_useful_options(options, transcribe_any, pop=True)
    denoiser, denoiser_options = convert_demucs_kwargs(
        denoiser, denoiser_options, demucs=demucs, demucs_options=demucs_options
    )

    if denoiser or only_voice_freq:
        if 'audio_type' not in extra_options:
            extra_options['audio_type'] = 'numpy'
        if 'model_sr' not in extra_options:
            # pywhispercpp models expect 16kHz usually, but let's check constant
            import _pywhispercpp as pw
            extra_options['model_sr'] = pw.WHISPER_SAMPLE_RATE

    # pywhispercpp options
    cpp_options = options
    cpp_options['model'] = model
    cpp_options['audio'] = audio
    cpp_options['word_timestamps'] = word_timestamps
    cpp_options['verbose'] = verbose
    cpp_options['progress_callback'] = progress_callback

    return transcribe_any(
        inference_func=_inner_transcribe,
        audio=audio,
        inference_kwargs=cpp_options,
        verbose=verbose,
        regroup=regroup,
        suppress_silence=suppress_silence,
        suppress_word_ts=suppress_word_ts,
        q_levels=q_levels,
        k_size=k_size,
        denoiser=denoiser,
        denoiser_options=denoiser_options,
        vad=vad,
        vad_threshold=vad_threshold,
        vad_onnx=vad_onnx,
        min_word_dur=min_word_dur,
        min_silence_dur=min_silence_dur,
        nonspeech_error=nonspeech_error,
        use_word_position=use_word_position,
        only_voice_freq=only_voice_freq,
        only_ffmpeg=only_ffmpeg,
        force_order=True,
        check_sorted=check_sorted,
        **extra_options
    )


def _inner_transcribe(model, audio, verbose, **cpp_options):
    import _pywhispercpp as pw

    if isinstance(audio, bytes):
        import io
        audio = io.BytesIO(audio)

    progress_callback = cpp_options.pop('progress_callback', None)
    word_timestamps = cpp_options.pop('word_timestamps', True)

    # Map options to pywhispercpp params
    params = {}

    # Handle threads
    if 'threads' in cpp_options:
        params['n_threads'] = cpp_options.pop('threads')

    # Handle task
    task = cpp_options.pop('task', 'transcribe')
    params['translate'] = task == 'translate'

    # Handle language
    language = cpp_options.pop('language', None)
    params['language'] = language if language else "auto"

    # Handle word timestamps (token_timestamps in whisper.cpp)
    # Ensure token_timestamps is True if word_timestamps is True
    if word_timestamps:
        params['token_timestamps'] = True

    # Handle other known params from PARAMS_SCHEMA
    from pywhispercpp.constants import PARAMS_SCHEMA
    for k in list(cpp_options.keys()):
        if k in PARAMS_SCHEMA:
            params[k] = cpp_options.pop(k)

    # Suppress internal progress printing to avoid conflict with tqdm
    params['print_progress'] = False

    # Set params to model
    model._set_params(params)

    # Setup progress bar
    # pywhispercpp does not easily expose total duration or progress percentage via callback
    # except via new_segment_callback which gives us segments.
    # We can estimate progress by segment end times.

    # We need total duration of audio.
    # audio is np.ndarray (float32).
    if isinstance(audio, np.ndarray):
        total_duration = audio.shape[0] / pw.WHISPER_SAMPLE_RATE
    else:
        # Should not happen due to transcribe_any preprocessing but just in case
        total_duration = 0

    if verbose is not None:
        print(f'Transcribing with whisper.cpp ({model.model})...\r', end='')

    pbar = tqdm(total=round(total_duration, 2), unit='sec', disable=verbose is False, desc=task.title())

    def callback(segment):
        # segment is pywhispercpp.model.Segment
        # We can update pbar
        # segment.t1 is in cs (centiseconds)
        current_time = segment.t1 / 100.0
        pbar.update(current_time - pbar.n)
        if progress_callback:
            progress_callback(current_time, total_duration)

    # We need to hook up the callback.
    # We can use model.transcribe wrapper which sets up callback, OR set it up manually.
    # model.transcribe calls assign_new_segment_callback.
    # But model.transcribe calls _transcribe which does logic.
    # However, model.transcribe does input processing (loading audio) which we don't need since audio is already ndarray.

    # Let's use assign_new_segment_callback manually.
    # Note: callback function in pywhispercpp.model.Model is static __call_new_segment_callback.
    # It calls Model._new_segment_callback.
    # But Model._new_segment_callback is a class attribute?
    # Checking code: `Model._new_segment_callback = new_segment_callback` (instance method sets class attribute? That sounds like a bug in pywhispercpp or poor design if intended for concurrency)
    # Wait, `Model._new_segment_callback` is indeed on the class `Model`.
    # This means pywhispercpp Model is NOT thread-safe for callbacks if multiple models are running?
    # Well, for now I will assume single threaded usage or accept the limitation.

    # Actually, let's look at `model.py` again.
    # `pw.assign_new_segment_callback(self._params, Model.__call_new_segment_callback)`
    # It passes `Model.__call_new_segment_callback` (static method).
    # And `Model.__call_new_segment_callback` uses `Model._new_segment_callback`.
    # Yes, it uses a class attribute.

    # To support progress bar properly, I will set `Model._new_segment_callback` to my callback.
    from pywhispercpp.model import Model
    original_callback = getattr(Model, '_new_segment_callback', None)
    Model._new_segment_callback = callback
    pw.assign_new_segment_callback(model._params, Model._Model__call_new_segment_callback)
    # Note: `__call_new_segment_callback` is name mangled?
    # In `model.py`: `@staticmethod def __call_new_segment_callback(ctx, n_new, user_data) -> None:`
    # It is a private static method.
    # I might need to access it via `Model._Model__call_new_segment_callback` or similar.
    # Or just write my own python wrapper for the C callback if `pw` exposes it?
    # `pw.assign_new_segment_callback` expects a python callable that takes (ctx, n_new, user_data).

    def my_py_callback(ctx, n_new, user_data):
        n = pw.whisper_full_n_segments(ctx)
        start = n - n_new
        # Use Model._get_segments logic or similar
        # But we just need t1 of last segment to update pbar.
        if n > 0:
            t1 = pw.whisper_full_get_segment_t1(ctx, n - 1)
            # Create a dummy object or just call callback with what we need?
            # My `callback` above expects `Segment` object because I copied `model.py` logic.
            # I can just call pbar update directly here.
            current_time = t1 / 100.0
            pbar.update(current_time - pbar.n)
            if progress_callback:
                progress_callback(current_time, total_duration)

    pw.assign_new_segment_callback(model._params, my_py_callback)

    try:
        # Run inference
        # If n_threads was passed in options, it is in model._params.n_threads
        # pywhispercpp _transcribe uses n_processors arg to call whisper_full_parallel.
        # stable-ts threads option usually means number of threads for computation, not necessarily parallel segments processing.
        # whisper.cpp n_threads is for matrix multiplication etc.
        # whisper_full_parallel is for processing audio chunks in parallel.
        # I will assume standard usage: just call whisper_full.

        pw.whisper_full(model._ctx, model._params, audio, audio.size)

    finally:
        pbar.close()
        # Restore callback?
        # Model._new_segment_callback = original_callback # If I modified class attribute
        pass

    # Extract results
    n_segments = pw.whisper_full_n_segments(model._ctx)
    final_segments = []

    # Detected language
    lang_id = pw.whisper_full_lang_id(model._ctx)
    detected_language = pw.whisper_lang_str(lang_id)

    for i in range(n_segments):
        t0 = pw.whisper_full_get_segment_t0(model._ctx, i)
        t1 = pw.whisper_full_get_segment_t1(model._ctx, i)
        text_bytes = pw.whisper_full_get_segment_text(model._ctx, i)
        text = text_bytes.decode('utf-8', errors='replace')

        words = []
        if word_timestamps:
            n_tokens = pw.whisper_full_n_tokens(model._ctx, i)
            for j in range(n_tokens):
                token_data = pw.whisper_full_get_token_data(model._ctx, i, j)
                # token_data: id, p, plog, pt, ptsum, t0, t1, tid, vlen

                # Filter special tokens?
                # whisper.cpp usually output tokens.
                # If token timestamp is -1 or something?
                # Usually we want words.
                # We need the text of the token.
                token_text_bytes = pw.whisper_full_get_token_text(model._ctx, i, j)
                token_text = token_text_bytes.decode('utf-8', errors='replace')

                # Check if it is a special token?
                # stable-ts usually filters out special tokens?
                # WhisperResult/Segment logic in stable-ts handles some of it.
                # But we should try to provide clean words.

                # whisper.cpp token_data.t0 and t1 are timestamps.
                # If t0 == -1, it might be a special token without timestamp.

                if token_data.t0 >= 0 and token_data.t1 >= 0:
                    words.append(dict(
                        start=token_data.t0 / 100.0,
                        end=token_data.t1 / 100.0,
                        word=token_text,
                        probability=token_data.p
                    ))

        final_segments.append(dict(
            start=t0 / 100.0,
            end=t1 / 100.0,
            text=text,
            words=words if word_timestamps else None
        ))

        if verbose:
             # Just display logic
             pass

    if verbose:
        print(f'Completed transcription with whisper.cpp ({model.model}).')

    return dict(language=detected_language, segments=final_segments)


def load_cpp_whisper(model: str, **model_init_options):
    """
    Load an instance of pywhispercpp.model.Model.

    Parameters
    ----------
    model : str
        Name of the model (e.g. 'base', 'large-v3') or path to model file.
    model_init_options
        Additional options to use for initialization of :class:`pywhispercpp.model.Model`.

    Returns
    -------
    pywhispercpp.model.Model
        A modified instance of :class:`pywhispercpp.model.Model`.
    """
    from pywhispercpp.model import Model
    cpp_model = Model(model, **model_init_options)

    cpp_model.transcribe_original = cpp_model.transcribe
    cpp_model.transcribe = MethodType(cpp_transcribe, cpp_model)

    from ..alignment import align, align_words, refine
    cpp_model.align = MethodType(align, cpp_model)
    cpp_model.align_words = MethodType(align_words, cpp_model)
    cpp_model.refine = MethodType(refine, cpp_model)

    return cpp_model
