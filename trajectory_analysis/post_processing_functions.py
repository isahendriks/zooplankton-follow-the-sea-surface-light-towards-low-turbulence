import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np 


def load_xml(path):
    """    
    Loads .xml file and saves it as dataframe incl orientations and speed
    """

    tree = ET.parse(path)
    root = tree.getroot()

    data = []

    for particle_id, particle in enumerate(root.findall('particle')):
        for detection in particle.findall('detection'):

            # Combine particle and detection attributes
            entry = {
                'particle': particle_id,
                'nSpots': int(particle.attrib['nSpots']),
                't': int(detection.attrib['t']),
                'x': float(detection.attrib['x']),
                'y': float(detection.attrib['y']),
            }
            data.append(entry)

    df = pd.DataFrame(data)

    return df

def count_stationary_traj(df, threshold=0.0):
    """ 
    Calculates total distance moved for each trajectory based on starting and ending position
    and returns ids of trajectories that moved less than the treshold (considered stationary)
    """
    
    stat_ids = []
    for particle_id, group in df.groupby('particle'):
        x_start = group.iloc[0]['x']
        y_start = group.iloc[0]['y']
        x_end = group.iloc[-1]['x']
        y_end = group.iloc[-1]['y']

        distance = np.sqrt((x_end - x_start) ** 2 + (y_end - y_start) ** 2)

        if distance < threshold:
            stat_ids.append(particle_id)
    
    return stat_ids

def fill_gaps_linear(df, verbose=True):
    """Fill time gaps by linearly interpolating positions between consecutive detections.
    
    Identifies gaps where dt > 1 for each particle, then inserts missing time points with
    linearly interpolated x and y positions. Returns the gap-filled dataframe with updated dt.
    
    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns: particle, t, x, y
    verbose : bool, optional
        If True, prints number of gaps before and after filling. Default is True.
    
    Returns
    -------
    pd.DataFrame
        Sorted dataframe with filled gaps and recalculated dt column.
    """
    # Identify all gaps first (before modifying dataframe)
    df = df.sort_values(by=['particle', 't']).reset_index(drop=True)
    df['dt'] = df.groupby('particle', sort=False)['t'].diff()
    
    gap_indices = df[df['dt'] > 1].index
    if verbose:
        print(f'\nnumber of gaps before filling: {len(gap_indices)}')
    
    # Find gaps and collect gap info
    gap_data = []
    for idx in gap_indices:
        particle_id = df.loc[idx, 'particle']
        t_start = df.loc[idx - 1, 't']
        x_start = df.loc[idx - 1, 'x']
        y_start = df.loc[idx - 1, 'y']
        t_end = df.loc[idx, 't']
        x_end = df.loc[idx, 'x']
        y_end = df.loc[idx, 'y']
        
        # Generate missing frames
        gap_length = int(t_end - t_start - 1)
        for i in range(1, gap_length + 1):
            t_new = t_start + i
            x_new = x_start + (x_end - x_start) * (i / (gap_length + 1))
            y_new = y_start + (y_end - y_start) * (i / (gap_length + 1))
            gap_data.append({'particle': particle_id, 't': t_new, 'x': x_new, 'y': y_new})
            
    # Add all new entries at once
    if gap_data:
        df = pd.concat([df, pd.DataFrame(gap_data)], ignore_index=True)
        df = df.sort_values(by=['particle', 't']).reset_index(drop=True)
    
    # Recalculate dt and verify gaps are filled
    df = df.drop(columns=['dt'])
    df['dt'] = df.groupby('particle', sort=False)['t'].diff()
    gap_indices_after = df[df['dt'] > 1].index
    if verbose:
        print(f'number of gaps after filling: {len(gap_indices_after)}')
    
    return df

def slice_time_window(df, t_start=0, t_end=None):
    """Return a copy of df restricted to the requested time window."""
    if t_end is None:
        return df[df['t'] >= t_start].copy()
    return df[(df['t'] >= t_start) & (df['t'] <= t_end)].copy()
