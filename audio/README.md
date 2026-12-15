# Audio

Drop royalty-free tracks into one folder per mood:

```
audio/calm/
audio/tense/
audio/combat/
audio/mystery/
audio/tavern/
audio/horror/
audio/triumph/
```

Formats: .mp3 .ogg .wav .m4a .flac .opus. Any number of files per mood; one is picked at
random on each mood change (and on each Flashback cue) and crossfaded in over ~1.5s.
Moods with no files are shown disabled in the UI, and the AI only picks from moods that
have at least one track.

## Adding tracks from the app

The sidebar has an **Add your own track** section: pick a file, choose a mood folder, and
click **Upload to mood**. The file is saved into `audio/<mood>/` and the mood becomes
available immediately. Uploads are limited to 200 MB by default (set `MAX_UPLOAD_MB` to change
it), and a file with the same name as an existing track is saved with a numeric suffix
(for example `Track (2).mp3`) rather than overwriting it.

## Creating your own moods

Any folder you add under `audio/` becomes a mood, and the app picks it up automatically. You
can also create one in the sidebar under **Create a mood folder**. Names may contain letters,
numbers, spaces, `-` and `_` (up to 32 characters); names are lowercased. A custom mood
appears as a button, shows up in the upload dropdown, and is offered to the AI once it has at
least one track. The AI chooses moods by name, so a descriptive name like `rainy village`
works better than `m2`.
