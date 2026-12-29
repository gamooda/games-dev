use rodio::{Decoder, OutputStream, Sink, Source};
use std::io::Cursor;

const SNOW_FOOTSTEPS: [&[u8]; 5] = [
    include_bytes!("../assets/audio/footstep_snow_000.ogg"),
    include_bytes!("../assets/audio/footstep_snow_001.ogg"),
    include_bytes!("../assets/audio/footstep_snow_002.ogg"),
    include_bytes!("../assets/audio/footstep_snow_003.ogg"),
    include_bytes!("../assets/audio/footstep_snow_004.ogg"),
];

pub struct Audio {
    _stream: OutputStream,
    sink: Sink,
    variation: usize,
}

impl Audio {
    pub fn new() -> anyhow::Result<Self> {
        let (stream, handle) =
            OutputStream::try_default().map_err(|error| anyhow::anyhow!("Не найдено устройство вывода звука: {error}"))?;
        let sink = Sink::try_new(&handle)
            .map_err(|error| anyhow::anyhow!("Не удалось создать аудиоканал: {error}"))?;
        Ok(Self {
            _stream: stream,
            sink,
            variation: 0,
        })
    }

    pub fn set_volume(&self, volume: f32) {
        self.sink.set_volume(volume.clamp(0.0, 1.0));
    }

    pub fn footstep(&mut self) {
        let index = self.variation % SNOW_FOOTSTEPS.len();
        self.variation = self.variation.wrapping_add(1);
        if let Ok(source) = Decoder::new(Cursor::new(SNOW_FOOTSTEPS[index])) {
            self.sink.append(source.amplify(0.88));
        }
    }

    pub fn landing(&mut self) {
        let index = self.variation.wrapping_add(3) % SNOW_FOOTSTEPS.len();
        self.variation = self.variation.wrapping_add(1);
        if let Ok(source) = Decoder::new(Cursor::new(SNOW_FOOTSTEPS[index])) {
            self.sink.append(source.speed(0.72).amplify(1.12));
        }
    }
}
