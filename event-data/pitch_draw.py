# Python script to get data from a football pitch and draw it  

from mplsoccer import Pitch
import matplotlib.pyplot as plt
from statsbombpy import sb



# Fetch event data for a specific match
events = sb.events(match_id=3869685)

messi_passes = events[
    (events['player'] == 'Lionel Andrés Messi Cuccittini') &
    (events['type'] == 'Pass')
                      ]

print(events.columns.tolist())
pitch = Pitch(pitch_type='statsbomb', pitch_color='grass', line_color='white', stripe=True)
fig, ax = pitch.draw(figsize=(10, 7))


messi_passes['x'] = messi_passes['location'].apply(lambda x: x[0])
messi_passes['y'] = messi_passes['location'].apply(lambda x: x[1])
messi_passes['end_x'] = messi_passes['pass_end_location'].apply(lambda x: x[0])
messi_passes['end_y'] = messi_passes['pass_end_location'].apply(lambda x: x[1])

# Draw arrows
pitch.arrows(messi_passes.x, messi_passes.y,
             messi_passes.end_x, messi_passes.end_y,
             width=2, headwidth=10, headlength=10, color='gold', ax=ax, label='Messi Passes')

plt.title('Messi Passes - World Cup Final 2022', fontsize=20, color='black')
plt.show()