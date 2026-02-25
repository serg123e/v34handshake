ALL:
	python v34_modem_handshake.py v34_modem_handshake.wav
	python render_spectrogram.py v34_modem_handshake.wav

sim:
	python v34_handshake_sim.py v34_sim_handshake.wav --timeline
	python render_spectrogram.py v34_sim_handshake.wav

install:
	pip install numpy scipy
