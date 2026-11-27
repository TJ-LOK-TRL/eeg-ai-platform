from abc import ABC, abstractmethod
from typing import Generic, List, Type, TypeVar

from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.modules.auth.models import User
from backend.modules.documents.models import DocumentMixin
from backend.modules.documents.repository import OwnedRepository

TDocument = TypeVar('TDocument', bound=DocumentMixin)
TPayload = TypeVar('TPayload', bound=BaseModel)


class DocumentService(ABC, Generic[TDocument, TPayload]):
    """
    List/get/create/update/delete for one kind of saved document, on behalf
    of a user. Subclasses only say which model it is and how a save payload
    maps onto it (`_apply`) - access rules come from the repository.
    """

    def __init__(self, db: Session, model: Type[TDocument], label: str) -> None:
        self._db: Session = db
        self._model: Type[TDocument] = model
        self._repo: OwnedRepository[TDocument] = OwnedRepository(db, model, label)

    @abstractmethod
    def _apply(self, document: TDocument, payload: TPayload) -> None:
        """Copies a create/update payload onto the document."""

    def list(self, user: User) -> List[TDocument]:
        return self._repo.list_visible(user, self._model.updated_at.desc())

    def get(self, user: User, document_id: int) -> TDocument:
        return self._repo.get_visible(user, document_id)

    def create(self, user: User, payload: TPayload) -> TDocument:
        document: TDocument = self._model()
        document.owner_id = user.id
        self._apply(document, payload)
        self._repo.add(document)
        self._db.commit()
        self._db.refresh(document)
        return document

    def update(self, user: User, document_id: int, payload: TPayload) -> TDocument:
        document: TDocument = self._repo.get_editable(user, document_id)
        self._apply(document, payload)
        self._db.commit()
        self._db.refresh(document)
        return document

    def delete(self, user: User, document_id: int) -> None:
        document: TDocument = self._repo.get_editable(user, document_id)
        self._repo.delete(document)
        self._db.commit()
