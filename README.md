# Quinta da Regaleira Visitor Model

A GPU-accelerated agent-based model of visitor dynamics, queuing and crowd awareness in heritage destinations, implemented in [FLAME GPU 2](https://flamegpu.com/) through its Python interface (`pyflamegpu`).

The model simulates a full visiting day at Quinta da Regaleira, an estate in the Cultural Landscape of Sintra, a UNESCO World Heritage Site in Portugal. It is intended as a simulation component of *SintraTwin*, a Digital Twin under development to support visitor management across Sintra.

## Continuation of a previous model

This model continues and extends our earlier model of Pena Park, also in Sintra:

> D. Sampaio de Almeida, F. Brito e Abreu, I. Boavida-Portugal, "Simulating Crowding Scenarios in a World Heritage Tourism Destination", *Proc. of the 16th Int. Conf. on Simulation and Modeling Methodologies, Technologies and Applications (SIMULTECH 2026)*, SciTePress, 2026, pp. 619–630. DOI: [10.5220/0015243700004094](https://doi.org/10.5220/0015243700004094)

The code of the previous model is available at [duartealmeida/tourism_crowding_model](https://github.com/duartealmeida/tourism_crowding_model).

| Kept from the previous model | Added in this model |
|---|---|
| Social force model with group cohesion | First-come, first-served queues at points of interest (POIs) with limited capacity |
| Stochastic route choice | Crowd-aware destination choice, based on expected waiting time and density |
| Walkable grids derived from OpenStreetMap | Navigation through underground passages |
| Crowding measured by Level of Service (LoS) | Balking, when the expected wait is too long, and reneging, when a POI closes |

## How it works

Visitors move as individual pedestrians, but decisions are made by groups. Each group repeats this cycle until its time runs out or no POI is left to visit, and then walks to the exit:

1. **Choose a POI** with a multinomial logit rule. Popularity makes a POI more attractive; distance makes it less so. Crowd-aware groups also penalise expected waiting time and density.
2. **Walk to it**, following precomputed flow fields while avoiding obstacles and other visitors.
3. **Enter or queue**, if the POI has limited capacity. Groups give up if the expected wait is too long.
4. **Stay** for the dwell time of the POI, then choose again.

| Entity | Role |
|---|---|
| Pedestrian | Individual visitor who moves through the site |
| Group | Makes all decisions for its members |
| POI | Attraction with a dwell time, an optional capacity and a queue |
| Grid cell | Stores precomputed navigation data |

The main outputs are the share of person-time at LoS D or worse, peak visitors, queue lengths, waiting times, and POIs and zones visited.

## Installation and usage

An NVIDIA GPU with CUDA support is required.

1. Create a virtual environment and install the dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install numpy
   ```

2. Install the version of `pyflamegpu` that is compatible with your installed version of CUDA. See the [FLAME GPU 2 Python tutorial](https://colab.research.google.com/github/FLAMEGPU/FLAMEGPU2-tutorial-python/blob/google-colab/FLAME_GPU_2_python_tutorial.ipynb#scrollTo=CmNnjxEZfyWc) for instructions.

3. Set the parameters, which are currently configured as global constants in the code.

4. With the virtual environment active, run the model from the root folder of the repository:

   ```bash
   python model.py
   ```

## Data

Spatial data: © OpenStreetMap contributors, available under the [Open Database License](https://www.openstreetmap.org/copyright), obtained through [BBBike.org](https://www.bbbike.org/) and edited in QGIS.

## Citation

If you use this model, please cite the previous paper (DOI above) and the article that describes this version:

> D. Sampaio de Almeida, F. Brito e Abreu, I. Boavida-Portugal, "Towards a Digital Twin for Managing Overtourism: An Agent-Based Model of Visitor Crowding in a World Heritage Site", manuscript in preparation.

## Authors

- Duarte Sampaio de Almeida, ISTAR-IUL, Instituto Universitário de Lisboa (ISCTE-IUL) · [ORCID](https://orcid.org/0000-0001-5459-4113)
- Fernando Brito e Abreu, ISTAR-IUL, Instituto Universitário de Lisboa (ISCTE-IUL) · [ORCID](https://orcid.org/0000-0002-9086-4122)
- Inês Boavida-Portugal, Centre of Geographical Studies, University of Lisbon, and Associated Laboratory Terra · [ORCID](https://orcid.org/0000-0001-9932-9241)

## Acknowledgements

Partially supported by Fundação para a Ciência e a Tecnologia, I.P. (FCT), ISTAR-Iscte project [UID/04466/2025](https://doi.org/10.54499/UID/04466/2025).
