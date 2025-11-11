
class Uri(str):
    def __new__(
        cls,
        uri: str | None = None,
        *,
        namespace: str = None,
        entity: str = None,
        gid: str = None,
    ):
        """Instantiate the string representation of the URI."""
        if uri is None:
            uri = f"{namespace}:{entity}:{gid}"
        return super(Uri, cls).__new__(cls, uri)

    def __init__(
        self,
        uri: str | None = None,
        *,
        namespace: str = None,
        entity: str = None,
        gid: str = None,
    ):
        """Initialise the URI attributes."""
        if uri is None and any(atom is None for atom in (namespace, entity, gid)):
            raise ValueError(f"Invalid URI: namespace = {namespace}, entity = {entity}, gid = {gid}")

        if isinstance(uri, str):
            atoms = uri.split(":", 2)

            if len(atoms) != 3:
                raise ValueError(f"invalid URI: {uri}")

            namespace, entity, gid = atoms

        namespace, entity, gid = str(namespace), str(entity), str(gid)

        if any(atom == "" for atom in (namespace, entity, gid)):
            raise ValueError(f"Invalid URI: namespace = {namespace}, entity = {entity}, gid = {gid}")

        self._namespace = namespace
        self._entity = entity
        self._gid = gid

        super().__init__()

    def __str__(self):
        return f"{self._namespace}:{self._entity}:{self._gid}"

    def __hash__(self):
        return hash((self._namespace, self._entity, self._gid))

    def __repr__(self):
        return f'Uri(namespace="{self._namespace}", entity="{self._entity}", gid="{self._gid}")'

    def __iter__(self):
        yield "namespace", self._namespace
        yield "entity", self._entity
        yield "gid", self._gid

    @property
    def namespace(self):
        """Get the URI namespace."""
        return self._namespace

    @property
    def entity(self):
        """Get the URI entity."""
        return self._entity

    @property
    def gid(self):
        """Get the URI gid."""
        return self._gid

    def check_is(self, *, namespace: str, entity: str) -> bool:
        """Returns True if the URI has matching namespace and entity."""
        return (self._namespace, self._entity) == (namespace, entity)

    def assert_is(self, *, namespace: str, entity: str):
        """Raises `ValueError`"""
        if not self.check_is(namespace=namespace, entity=entity):
            raise ValueError(f"URI namespace ({namespace}) and/or entity ({entity}) do not match: {self}")

    # The __get_validators__ and __validate__ methods allow Pydantic to parse `Uri` fields on models correctly.
    # Ref https://docs.pydantic.dev/usage/types/#custom-data-types
    @classmethod
    def __get_validators__(cls):
        yield cls.__validate__

    @classmethod
    def __validate__(cls, v):
        if not isinstance(v, str):
            raise TypeError('string required')
        return cls(v)
