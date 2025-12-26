ALL:
	python v34_modem_handshake.py v34_modem_handshake.wav
	python render_spectrogram.py v34_modem_handshake.wav

install:
	pip install numpy scipy
